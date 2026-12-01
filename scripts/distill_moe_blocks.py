#!/usr/bin/env python3
"""Sequential Layer-Wise Full-Rank Nonlinear MoE-to-MoE Distillation (Low Host-RAM Dual-GPU Edition).

Memory-optimized architecture (~8-12 GB peak host RAM instead of ~58 GB!):
  - Teacher lives on `--teacher-device` (default cuda:1, 13.8 GB VRAM -> 0 GB host RAM!).
  - Student lives on `--device` (default cuda:0, 4-7.4 GB VRAM -> 0 GB host RAM!).
  - `x_flat` and `y_teacher` are placed directly on `--device` GPU VRAM when headroom allows
    (eliminating both 8.6 GB host RAM AND CPU/PCIe contention -> ~2x faster!), falling back
    automatically to zero-copy CPU tensors if VRAM is tight.
  - Holdout Teacher reference logits (5.8 GB) are freed immediately after `[BEFORE]` eval and
    recomputed cleanly at `[AFTER]`.
  - Single shared RoPE `pos_emb` / `pos_ids` (0.002 GB instead of 1.07 GB).
  - Explicit `gc.collect()` + glibc `malloc_trim(0)` after every layer.
  - Per-layer `_layer_cache/layer_XX.pt` auto-resume.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.compress_moe_lrc import load_calib_batches
from scripts.explore_4x_math import eval_batches_ce_and_kl, load_sft_calib_batches
from twyd.moe_compress.block_distill import BlockDistillConfig, distill_moe_layer_fullrank


def _trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _rss_gb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


@torch.no_grad()
def embed_batches_low_ram(
    student: torch.nn.Module,
    calib_batches: List[torch.Tensor],
    device: torch.device,
) -> Tuple[List[torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Run embeddings once -> CPU bf16 hidden list + ONE shared RoPE `(cos, sin)` & `pos_ids`."""
    h_list: List[torch.Tensor] = []
    bsz, seqlen = calib_batches[0].shape
    pid = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
    pe = None
    for batch in calib_batches:
        ids = batch.to(device=device, non_blocking=True)
        h = student.model.embed_tokens(ids)
        if pe is None:
            pe = student.model.rotary_emb(h, pid)
        h_list.append(h.to(device="cpu", dtype=torch.bfloat16))
    assert pe is not None
    return h_list, (pe[0].detach(), pe[1].detach()), pid.detach()


@torch.no_grad()
def capture_pre_mlp_and_teacher_y(
    s_layer: torch.nn.Module,
    t_mlp: torch.nn.Module,
    h_stu: List[torch.Tensor],
    pe: Tuple[torch.Tensor, torch.Tensor],
    pid: torch.Tensor,
    s_dev: torch.device,
    t_dev: torch.device,
    cache_on_gpu: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capture pre-MLP `x_flat` on `s_dev` and exact 64-expert Teacher `y_teacher` on `t_dev`.

    Allocates `[N, H]` bf16 directly on `s_dev` (if `cache_on_gpu`) or CPU (zero-copy).
    """
    n_tot = sum(h.shape[0] * h.shape[1] for h in h_stu)
    H = h_stu[0].shape[-1]
    store_dev = s_dev if cache_on_gpu else torch.device("cpu")
    x_out = torch.empty((n_tot, H), dtype=torch.bfloat16, device=store_dev)
    y_out = torch.empty((n_tot, H), dtype=torch.bfloat16, device=store_dev)

    offset = 0
    for h_cpu in h_stu:
        h = h_cpu.to(device=s_dev, dtype=torch.bfloat16, non_blocking=True)
        normed = s_layer.input_layernorm(h)
        attn_out, _ = s_layer.self_attn(
            hidden_states=normed,
            attention_mask=None,
            position_embeddings=pe,
            position_ids=pid,
            use_cache=False,
        )
        pre_mlp = s_layer.post_attention_layernorm(h + attn_out)
        xf = pre_mlp.reshape(-1, H)
        n_b = xf.shape[0]
        x_out[offset : offset + n_b].copy_(xf.to(device=store_dev, dtype=torch.bfloat16))

        # Run 64-expert teacher MLP on t_dev (no host RAM allocation!)
        yt = t_mlp(xf.to(device=t_dev, dtype=torch.bfloat16).unsqueeze(0)).squeeze(0)
        y_out[offset : offset + n_b].copy_(yt.to(device=store_dev, dtype=torch.bfloat16))
        offset += n_b

    return x_out, y_out


@torch.no_grad()
def advance_hidden_inplace(
    s_layer: torch.nn.Module,
    h_stu: List[torch.Tensor],
    pe: Tuple[torch.Tensor, torch.Tensor],
    pid: torch.Tensor,
    s_dev: torch.device,
) -> None:
    """Advance `h_stu` IN-PLACE (zero extra 4.3 GB list copy!)."""
    for i in range(len(h_stu)):
        h = h_stu[i].to(device=s_dev, dtype=torch.bfloat16, non_blocking=True)
        out = s_layer(h, position_embeddings=pe, position_ids=pid)
        h_next = out[0] if isinstance(out, tuple) else out
        h_stu[i].copy_(h_next.to(device="cpu", dtype=torch.bfloat16))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sequential Layer-Wise Full-Rank MoE-to-MoE Block Distillation (Low RAM)")
    p.add_argument("--teacher", default=os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct"))
    p.add_argument("--student", default=os.path.join(ROOT, "output/moe_lrc/olmoe-prog-bal-e16-k8"))
    p.add_argument("--out", default=os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8"))
    p.add_argument("--num-seqs", type=int, default=1024, help="Total sequences (half prose/knowledge + half open SFT/QA)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps-per-layer", type=int, default=1200)
    p.add_argument("--batch-tokens", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--router-lr-scale", type=float, default=2.0)
    p.add_argument("--cos-weight", type=float, default=0.2)
    p.add_argument("--aux-weight", type=float, default=0.01)
    p.add_argument("--loss-mode", default="global", choices=["global", "tok_rel"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--teacher-device", default="cuda:1", help="Device for frozen Teacher (cuda:1 saves 14 GB host RAM!)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_total = time.time()
    s_dev = torch.device(args.device)
    t_dev = torch.device(args.teacher_device if torch.cuda.device_count() > 1 else args.device)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.teacher)

    # Build balanced 50% Prose/Knowledge + 50% Open Instruct/QA (sft_paper8) dataset
    half_seqs = args.num_seqs // 2
    prose_sources = [
        os.path.join(ROOT, "data/pt_knowledge.jsonl"),
        os.path.join(ROOT, "data/fw_score4_200M.jsonl"),
        os.path.join(ROOT, "data/pt_cosmopedia_v3_pool.jsonl"),
    ]
    prose_sources = [p for p in prose_sources if os.path.isfile(p)]
    prose_batches = load_calib_batches(tok, prose_sources, num_seqs=half_seqs, seq_len=args.seq_len, batch_size=4)
    sft_batches = load_sft_calib_batches(
        tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=half_seqs, seq_len=args.seq_len, batch_size=4, skip_rows=0
    )
    calib_batches: List[torch.Tensor] = []
    for a, b in zip(prose_batches, sft_batches):
        calib_batches.append(a)
        calib_batches.append(b)
    del prose_batches, sft_batches
    tot_tokens = sum(b.numel() for b in calib_batches)
    print(f"[distill_blocks] balanced dataset ready: {len(calib_batches)} batches = {tot_tokens:,} tokens | RSS={_rss_gb():.1f}G", flush=True)

    # Disjoint holdouts for before/after verification
    holdout_prose = load_calib_batches(tok, [os.path.join(ROOT, "data/fineweb_edu_holdout.jsonl")], num_seqs=32, seq_len=512, batch_size=2)
    holdout_qa = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=24, seq_len=512, batch_size=2, skip_rows=50000)

    load_kw = {"dtype": torch.bfloat16, "experts_implementation": "eager", "low_cpu_mem_usage": True}

    print(f"[distill_blocks] loading Teacher -> {t_dev} & Student -> {s_dev} (0 GB model host RAM!) ...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, device_map={"": str(t_dev)}, **load_kw).eval()
    student = AutoModelForCausalLM.from_pretrained(args.student, device_map={"": str(s_dev)}, **load_kw).eval()

    _, t_ppl_p, _, ref_prose = eval_batches_ce_and_kl(teacher, holdout_prose, str(t_dev))
    _, t_ppl_q, _, ref_qa = eval_batches_ce_and_kl(teacher, holdout_qa, str(t_dev))
    print(f"[TEACHER] E=64 k=8 | Prose PPL={t_ppl_p:.2f} | QA PPL={t_ppl_q:.2f}", flush=True)

    _, b_ppl_p, b_kl_p, _ = eval_batches_ce_and_kl(student, holdout_prose, str(s_dev), ref_prose)
    _, b_ppl_q, b_kl_q, _ = eval_batches_ce_and_kl(student, holdout_qa, str(s_dev), ref_qa)
    print(
        f"[BEFORE]  E={student.config.num_experts} k={student.config.num_experts_per_tok} | "
        f"Prose PPL={b_ppl_p:.2f} KL={b_kl_p:.4f} | QA PPL={b_ppl_q:.2f} KL={b_kl_q:.4f} | SumKL={b_kl_p+b_kl_q:.4f}",
        flush=True,
    )
    # Free 5.8 GB of fp32 holdout reference logits during layer-wise loop!
    del ref_prose, ref_qa
    _trim_host_ram()

    h_stu, pe, pid = embed_batches_low_ram(student, calib_batches, s_dev)
    del calib_batches
    _trim_host_ram()

    # Check if x_flat + y_teacher fits directly in s_dev VRAM (eliminating 8.6 GB host RAM + CPU contention!)
    H = student.config.hidden_size
    xy_bytes = 2 * tot_tokens * H * 2  # 2 tensors, bf16
    free_vram, _ = torch.cuda.mem_get_info(s_dev) if s_dev.type == "cuda" else (0, 0)
    # Reserve 4.5 GB headroom for fp32 master + AdamW + batch activations
    cache_on_gpu = (s_dev.type == "cuda") and (free_vram > xy_bytes + int(4.5 * 1024**3))
    print(
        f"[distill_blocks] xy_cache={'GPU(' + str(s_dev) + ')' if cache_on_gpu else 'CPU(zero-copy)'} "
        f"(xy={xy_bytes/1024**3:.2f}G, free_vram={free_vram/1024**3:.2f}G, RSS={_rss_gb():.1f}G)",
        flush=True,
    )

    cfg = BlockDistillConfig(
        steps_per_layer=args.steps_per_layer,
        batch_tokens=args.batch_tokens,
        lr=args.lr,
        router_lr_scale=args.router_lr_scale,
        cos_weight=args.cos_weight,
        aux_weight=args.aux_weight,
        loss_mode=args.loss_mode,
    )

    layer_stats = []
    n_layers = len(student.model.layers)
    cache_dir = os.path.join(args.out, "_layer_cache")
    os.makedirs(cache_dir, exist_ok=True)
    for l_idx in range(n_layers):
        l_ckpt = os.path.join(cache_dir, f"layer_{l_idx:02d}.pt")
        l_meta = os.path.join(cache_dir, f"layer_{l_idx:02d}.json")
        s_layer = student.model.layers[l_idx]
        if os.path.isfile(l_ckpt) and os.path.isfile(l_meta):
            s_layer.mlp.load_state_dict(torch.load(l_ckpt, map_location=s_dev, weights_only=True))
            st_dict = json.load(open(l_meta))
            layer_stats.append(st_dict)
            print(
                f"[block-distill] L{l_idx:02d} RESUMED from cache (valMSE {st_dict['init_val_rel_mse']:.4f} -> "
                f"{st_dict['best_val_rel_mse']:.4f}) | RSS={_rss_gb():.1f}G",
                flush=True,
            )
        else:
            x_flat, y_teacher = capture_pre_mlp_and_teacher_y(
                s_layer, teacher.model.layers[l_idx].mlp, h_stu, pe, pid, s_dev, t_dev, cache_on_gpu=cache_on_gpu
            )
            st = distill_moe_layer_fullrank(s_layer.mlp, x_flat, y_teacher, cfg, layer_idx=l_idx, device=s_dev, verbose=True)
            st_dict = asdict(st)
            layer_stats.append(st_dict)
            torch.save({k: v.detach().cpu() for k, v in s_layer.mlp.state_dict().items()}, l_ckpt)
            json.dump(st_dict, open(l_meta, "w"), indent=2)
            del x_flat, y_teacher
            torch.cuda.empty_cache()
            _trim_host_ram()
            print(f"[block-distill] L{l_idx:02d} saved cache | RSS={_rss_gb():.1f}G", flush=True)

        # Advance student hidden states IN-PLACE (zero extra 4.3 GB copy!)
        advance_hidden_inplace(s_layer, h_stu, pe, pid, s_dev)

    shutil.rmtree(cache_dir, ignore_errors=True)
    del h_stu, pe, pid
    torch.cuda.empty_cache()
    _trim_host_ram()

    # Final evaluation against Teacher holdout logits
    _, _, _, ref_prose = eval_batches_ce_and_kl(teacher, holdout_prose, str(t_dev))
    _, _, _, ref_qa = eval_batches_ce_and_kl(teacher, holdout_qa, str(t_dev))
    del teacher
    torch.cuda.empty_cache()

    _, a_ppl_p, a_kl_p, _ = eval_batches_ce_and_kl(student, holdout_prose, str(s_dev), ref_prose)
    _, a_ppl_q, a_kl_q, _ = eval_batches_ce_and_kl(student, holdout_qa, str(s_dev), ref_qa)
    del ref_prose, ref_qa
    _trim_host_ram()

    print(
        f"\n[AFTER]   E={student.config.num_experts} k={student.config.num_experts_per_tok} | "
        f"Prose PPL={a_ppl_p:.2f} KL={a_kl_p:.4f} | QA PPL={a_ppl_q:.2f} KL={a_kl_q:.4f} | SumKL={a_kl_p+a_kl_q:.4f}",
        flush=True,
    )

    student.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)

    report = {
        "config": asdict(cfg),
        "tokens": tot_tokens,
        "teacher": {"prose_ppl": t_ppl_p, "qa_ppl": t_ppl_q},
        "before": {"prose_ppl": b_ppl_p, "prose_kl": b_kl_p, "qa_ppl": b_ppl_q, "qa_kl": b_kl_q, "sum_kl": b_kl_p + b_kl_q},
        "after": {"prose_ppl": a_ppl_p, "prose_kl": a_kl_p, "qa_ppl": a_ppl_q, "qa_kl": a_kl_q, "sum_kl": a_kl_p + a_kl_q},
        "mean_init_val_mse": sum(s["init_val_rel_mse"] for s in layer_stats) / len(layer_stats),
        "mean_best_val_mse": sum(s["best_val_rel_mse"] for s in layer_stats) / len(layer_stats),
        "total_elapsed_min": (time.time() - t_total) / 60.0,
        "layers": layer_stats,
    }
    json.dump(report, open(os.path.join(args.out, "block_distill_report.json"), "w"), indent=2)
    print(
        f"[distill_blocks] DONE in {report['total_elapsed_min']:.1f} min -> {args.out} | "
        f"mean valMSE {report['mean_init_val_mse']:.4f} -> {report['mean_best_val_mse']:.4f} | RSS={_rss_gb():.1f}G",
        flush=True,
    )


if __name__ == "__main__":
    main()
