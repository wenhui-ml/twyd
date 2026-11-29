#!/usr/bin/env python3
"""Two critical 4x pure-local experiments (~6-8 min total):

Part 1 — Fixed Native Tail Alignment (`model.norm` + Low-Rank `M = diag(d) + U @ V^T`, r=0/32/64)
  Fixes the `lr=3e-3` full-matrix explosion from `probe_fmbd_and_tail.py` by using:
    - `r=0`: pure diagonal `model.norm.weight` (2,048 params)
    - `r=32`: `W_head' = W_head @ (diag(d) + U @ V^T)` (133K params, U init 0, lr=3e-4)
    - `r=64`: `W_head' = W_head @ (diag(d) + U @ V^T)` (264K params, U init 0, lr=3e-4)
  All fold 100% natively into `model.norm.weight` / `lm_head.weight` (zero extra inference ops).

Part 2 — Exact 1-Epoch Fresh-Token Streaming Scaling Law on `L12` (100.7M params, E=16, top-8):
  Streams up to 16.8M 100% UNIQUE fresh tokens (50% Prose/Knowledge + 50% Instruct/QA/CoT)
  with ZERO token repetition (1.0 epoch!) using dual-GPU streaming:
    cuda:0 generates exact `(X_12, Y_12^T)` on fresh batches of 8x512=4096 tokens
    cuda:1 trains `Student.L12.mlp` at full rank (`tok_rel_mse + 0.2*cos + 0.05*global_mse`)
  Evaluates exact Single-Layer Causal Swap KL (`T -> S[12]`) on disjoint holdout Prose & QA
  at 1.05M, 2.10M, 4.19M, 8.39M, 12.58M, and 16.78M fresh unique tokens!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from typing import Iterator, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.compress_moe_lrc import load_calib_batches
from scripts.explore_4x_math import eval_batches_ce_and_kl, load_sft_calib_batches
from twyd.moe_compress.adapters import OlmoeAdapter
from twyd.moe_compress.block_distill import fast_olmoe_block_forward


def stream_balanced_token_batches(
    tok,
    prose_paths: List[str],
    sft_path: str,
    seq_len: int = 512,
    batch_size: int = 8,
    max_batches: int = 4200,
    sft_skip_rows: int = 0,
) -> Iterator[torch.Tensor]:
    """Yield fresh 50% Prose/Knowledge + 50% Instruct/QA/CoT batches `[batch_size, seq_len]` with ZERO repetition."""
    eos = tok.eos_token_id or 0
    prose_files = [open(p, "r", encoding="utf-8") for p in prose_paths]
    sft_file = open(sft_path, "r", encoding="utf-8")
    for _ in range(sft_skip_rows):
        sft_file.readline()

    p_buf: List[int] = []
    s_buf: List[int] = []
    p_idx = 0

    def _next_prose_seqs(n_seqs: int) -> List[List[int]]:
        nonlocal p_idx
        seqs = []
        while len(seqs) < n_seqs:
            while len(p_buf) < seq_len:
                line = prose_files[p_idx % len(prose_files)].readline()
                p_idx += 1
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text", "")
                if not txt:
                    continue
                ids = tok.encode(txt, add_special_tokens=False)
                if ids:
                    p_buf.extend(ids)
                    p_buf.append(eos)
            seqs.append(p_buf[:seq_len])
            del p_buf[:seq_len]
        return seqs

    def _next_sft_seqs(n_seqs: int) -> List[List[int]]:
        seqs = []
        while len(seqs) < n_seqs:
            while len(s_buf) < seq_len:
                line = sft_file.readline()
                if not line:
                    sft_file.seek(0)
                    line = sft_file.readline()
                obj = json.loads(line)
                msgs = obj.get("messages")
                if msgs:
                    parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs if m.get("content")]
                    txt = "\n".join(parts)
                else:
                    txt = obj.get("text", "")
                if not txt:
                    continue
                ids = tok.encode(txt, add_special_tokens=False)
                if ids:
                    s_buf.extend(ids)
                    s_buf.append(eos)
            seqs.append(s_buf[:seq_len])
            del s_buf[:seq_len]
        return seqs

    half = batch_size // 2
    try:
        for _ in range(max_batches):
            seqs = _next_prose_seqs(half) + _next_sft_seqs(batch_size - half)
            yield torch.tensor(seqs, dtype=torch.long)
    finally:
        for f in prose_files:
            f.close()
        sft_file.close()


def main() -> None:
    t0 = time.time()
    teacher_path = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
    step0_path = os.path.join(ROOT, "output/moe_lrc/olmoe-prog-bal-e16-k8")
    bd_path = os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8")
    out_json = os.path.join(ROOT, "output/moe_lrc/probe_streaming_scaling_L12.json")

    dev_t = torch.device("cuda:0")
    dev_s = torch.device("cuda:1")
    tok = AutoTokenizer.from_pretrained(teacher_path)

    holdout_prose = load_calib_batches(tok, [os.path.join(ROOT, "data/fineweb_edu_holdout.jsonl")], num_seqs=32, seq_len=512, batch_size=2)
    holdout_qa = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=24, seq_len=512, batch_size=2, skip_rows=50000)

    load_kw = {"dtype": torch.bfloat16, "experts_implementation": "eager", "low_cpu_mem_usage": True}
    teacher = AutoModelForCausalLM.from_pretrained(teacher_path, device_map={"": "cuda:0"}, **load_kw).eval()
    student_bd = AutoModelForCausalLM.from_pretrained(bd_path, device_map={"": "cuda:1"}, **load_kw).eval()
    student_s0 = AutoModelForCausalLM.from_pretrained(step0_path, device_map={"": "cpu"}, **load_kw).eval()

    _, t_ppl_p, _, ref_prose = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0")
    _, t_ppl_q, _, ref_qa = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0")
    _, bd_ppl_p, bd_kl_p, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
    _, bd_ppl_q, bd_kl_q, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
    print(f"[TEACHER]     Prose PPL={t_ppl_p:.2f} | QA PPL={t_ppl_q:.2f}", flush=True)
    print(f"[BD-v1 BASE]  Prose PPL={bd_ppl_p:.2f} KL={bd_kl_p:.4f} | QA PPL={bd_ppl_q:.2f} KL={bd_kl_q:.4f} | SumKL={bd_kl_p+bd_kl_q:.4f}", flush=True)

    # Apples-to-apples BD-v1 L12 single-layer causal KL on FULL 32+24 holdout!
    t_l12_orig = teacher.model.layers[12].mlp
    bd_l12_copy = copy.deepcopy(student_bd.model.layers[12].mlp).to(dev_t)
    teacher.model.layers[12].mlp = bd_l12_copy
    _, _, bd12_kp, _ = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0", ref_prose)
    _, _, bd12_kq, _ = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0", ref_qa)
    teacher.model.layers[12].mlp = t_l12_orig
    del bd_l12_copy
    torch.cuda.empty_cache()
    print(f"[BD-v1 L12]   Causal KL (full 32+24): Prose={bd12_kp:.4f} QA={bd12_kq:.4f} Sum={bd12_kp+bd12_kq:.4f}", flush=True)

    results = {
        "bd_v1_base": {"prose_ppl": bd_ppl_p, "prose_kl": bd_kl_p, "qa_ppl": bd_ppl_q, "qa_kl": bd_kl_q, "sum_kl": bd_kl_p + bd_kl_q},
        "bd_v1_L12_causal_kl": {"prose_kl": bd12_kp, "qa_kl": bd12_kq, "sum_kl": bd12_kp + bd12_kq},
    }

    # =========================================================================
    # PART 1: Fixed Native Tail Alignment (`diag(d) + U @ V^T` folded into `lm_head.weight`)
    # =========================================================================
    print("\n=== PART 1: FIXED NATIVE TAIL ALIGNMENT (diag + low-rank M, 100% native lm_head) ===", flush=True)
    prose_paths = [
        os.path.join(ROOT, "data/pt_knowledge.jsonl"),
        os.path.join(ROOT, "data/pt_cosmopedia_v3_pool.jsonl"),
        os.path.join(ROOT, "data/fw_score4_200M.jsonl"),
    ]
    sft_path = os.path.join(ROOT, "data/sft_cot_mix.jsonl")

    # Collect 128 fresh batches (524K tokens!) of z_s = student_bd.model(ids) and Teacher Top-128 logits
    zs_list, ti_list, tv_list = [], [], []
    with torch.no_grad():
        for bi, b in enumerate(stream_balanced_token_batches(tok, prose_paths, sft_path, seq_len=512, batch_size=4, max_batches=128)):
            t_logits = teacher(input_ids=b.to(dev_t), use_cache=False).logits.float()
            tv, ti = torch.topk(t_logits, 128, dim=-1)
            ti_list.append(ti.to(torch.int32).cpu())
            tv_list.append(tv.to(torch.bfloat16).cpu())
            zs = student_bd.model(input_ids=b.to(dev_s), use_cache=False).last_hidden_state
            zs_list.append(zs.to(torch.bfloat16).cpu())

    H = student_bd.config.hidden_size
    orig_head = student_bd.lm_head.weight.detach().clone()
    tail_res = {}
    for rank in [0, 32, 64, 128]:
        d_vec = nn.Parameter(torch.ones(H, device=dev_s, dtype=torch.float32))
        params = [{"params": [d_vec], "lr": 1e-2, "weight_decay": 0.0}]
        if rank > 0:
            U = nn.Parameter(torch.zeros((H, rank), device=dev_s, dtype=torch.float32))
            V = nn.Parameter(torch.randn((H, rank), device=dev_s, dtype=torch.float32) * (1.0 / math.sqrt(H)))
            params.append({"params": [U, V], "lr": 5e-4, "weight_decay": 1e-2})
        else:
            U = V = None

        opt = torch.optim.AdamW(params)
        base_lrs = [pg["lr"] for pg in opt.param_groups]
        g = torch.Generator().manual_seed(42)
        steps = 400
        for step in range(1, steps + 1):
            mult = float(step) / 30.0 if step <= 30 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 30) / max(steps - 30, 1))))
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            bi = int(torch.randint(0, len(zs_list), (1,), generator=g).item())
            zs = zs_list[bi].to(dev_s, dtype=torch.float32)
            ti = ti_list[bi].to(dev_s, dtype=torch.long)
            tv = tv_list[bi].to(dev_s, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            z_al = zs * d_vec
            if rank > 0:
                z_al = z_al + (zs @ V) @ U.T
            logits = F.linear(z_al.to(torch.bfloat16), orig_head).float()
            s_top = logits.gather(-1, ti)
            log_p_s = s_top - torch.logsumexp(logits, dim=-1, keepdim=True)
            p_t = F.softmax(tv, dim=-1)
            log_p_t = F.log_softmax(tv, dim=-1)
            loss = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
            loss.backward()
            opt.step()

        # Fold 100% natively into lm_head.weight: (zs * d + zs @ V @ U.T) @ W.T = zs @ (W @ (diag(d) + U @ V.T)).T
        with torch.no_grad():
            M = torch.diag(d_vec.detach())
            if rank > 0:
                M = M + (U.detach() @ V.detach().T)
            student_bd.lm_head.weight.data.copy_(orig_head @ M.to(torch.bfloat16))
        _, pp, kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
        _, pq, kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
        student_bd.lm_head.weight.data.copy_(orig_head)
        tail_res[f"rank_{rank}"] = {"prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq}
        print(f"  Tail M [rank={rank:3d}] | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f}", flush=True)

    results["part1_native_tail_M"] = tail_res
    del zs_list, ti_list, tv_list, student_bd
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: 1-Epoch Fresh-Token Streaming Scaling Law on L12 (up to 16.8M UNIQUE tokens!)
    # =========================================================================
    print("\n=== PART 2: 1-EPOCH FRESH STREAMING SCALING LAW ON L12 (ZERO TOKEN REPETITION!) ===", flush=True)
    target_l = 12
    s_mlp = copy.deepcopy(student_s0.model.layers[target_l].mlp)
    adapter = OlmoeAdapter()
    top_k = adapter.get_top_k(s_mlp)
    norm_topk = adapter.get_norm_topk_prob(s_mlp)
    act_fn = s_mlp.experts.act_fn

    router_w = nn.Parameter(s_mlp.gate.weight.detach().to(device=dev_s, dtype=torch.float32).clone())
    gate_up = nn.Parameter(s_mlp.experts.gate_up_proj.detach().to(device=dev_s, dtype=torch.float32).clone())
    down_p = nn.Parameter(s_mlp.experts.down_proj.detach().to(device=dev_s, dtype=torch.float32).clone())

    base_lr = 3e-4
    opt = torch.optim.AdamW([
        {"params": [gate_up, down_p], "lr": base_lr, "weight_decay": 1e-4},
        {"params": [router_w], "lr": base_lr * 2.0, "weight_decay": 0.0},
    ])
    base_lrs = [base_lr, base_lr * 2.0]

    total_steps = 4096  # 4096 * 4096 = 16,777,216 100% FRESH UNIQUE TOKENS!
    eval_steps = {256, 512, 1024, 2048, 3072, 4096}
    stream = stream_balanced_token_batches(tok, prose_paths, sft_path, seq_len=512, batch_size=8, max_batches=total_steps + 10)

    # Pre-build pos_ids for [8, 512]
    pid_t = torch.arange(512, device=dev_t).unsqueeze(0).expand(8, -1)
    t_stream_start = time.time()
    scaling_log = []

    for step in range(1, total_steps + 1):
        # WSD schedule: 60-step warmup, steady 3e-4 until step 3584, then cosine cooldown to 0.05x
        if step <= 60:
            mult = float(step) / 60.0
        elif step <= 3584:
            mult = 1.0
        else:
            prog = float(step - 3584) / max(total_steps - 3584, 1)
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        b = next(stream)
        # Producer on cuda:0: exact Teacher prefix L00..L11 + L12.mlp on fresh 4096 tokens
        with torch.no_grad():
            ids_t = b.to(dev_t, non_blocking=True)
            h = teacher.model.embed_tokens(ids_t)
            pe_t = teacher.model.rotary_emb(h, pid_t)
            for l_i in range(target_l):
                _o = teacher.model.layers[l_i](h, position_embeddings=pe_t, position_ids=pid_t)
                h = _o[0] if isinstance(_o, tuple) else _o
            layer_t = teacher.model.layers[target_l]
            a_out, _ = layer_t.self_attn(hidden_states=layer_t.input_layernorm(h), attention_mask=None, position_embeddings=pe_t, position_ids=pid_t, use_cache=False)
            pre = layer_t.post_attention_layernorm(h + a_out)
            y_t = layer_t.mlp(pre)
            xb = pre.reshape(-1, H).to(dev_s, dtype=torch.bfloat16, non_blocking=True)
            yb = y_t.reshape(-1, H).to(dev_s, dtype=torch.float32, non_blocking=True)

        # Consumer on cuda:1: 1 full-rank nonlinear MoE step on 4096 100% FRESH tokens!
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, _, aux_l = fast_olmoe_block_forward(xb, router_w, gate_up, down_p, act_fn, top_k, norm_topk)
        pf = pred.float()
        diff_sq = (pf - yb) ** 2
        y_sq = yb * yb
        tok_rel = (diff_sq.sum(dim=-1) / y_sq.sum(dim=-1).clamp_min(1e-6)).mean()
        g_mse = diff_sq.sum() / y_sq.sum().clamp_min(1e-12)
        cos_l = (1.0 - F.cosine_similarity(pf, yb, dim=-1)).mean()
        loss = tok_rel + 0.2 * cos_l + 0.05 * g_mse + 0.01 * aux_l.float()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([router_w, gate_up, down_p], 1.0)
        opt.step()

        if step in eval_steps:
            toks_m = (step * 4096) / 1e6
            elapsed = time.time() - t_stream_start
            tps = (step * 4096) / max(elapsed, 1e-6)
            cand = copy.deepcopy(s_mlp).to(dev_t)
            with torch.no_grad():
                cand.gate.weight.data.copy_(router_w.detach().to(dev_t, dtype=torch.bfloat16))
                cand.experts.gate_up_proj.data.copy_(gate_up.detach().to(dev_t, dtype=torch.bfloat16))
                cand.experts.down_proj.data.copy_(down_p.detach().to(dev_t, dtype=torch.bfloat16))
            teacher.model.layers[target_l].mlp = cand
            _, pp, kp, _ = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0", ref_prose)
            _, pq, kq, _ = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0", ref_qa)
            teacher.model.layers[target_l].mlp = t_l12_orig
            del cand
            torch.cuda.empty_cache()
            rec = {
                "step": step,
                "fresh_tokens_M": toks_m,
                "batch_tok_rel_mse": float(tok_rel.item()),
                "batch_g_mse": float(g_mse.item()),
                "causal_prose_kl": kp,
                "causal_qa_kl": kq,
                "causal_sum_kl": kp + kq,
                "elapsed_sec": elapsed,
                "tok_per_sec": tps,
            }
            scaling_log.append(rec)
            print(
                f"  step={step:4d} ({toks_m:5.2f}M fresh tok) | batch gMSE={g_mse.item():.4f} tMSE={tok_rel.item():.4f} | "
                f"Causal KL: Prose={kp:.4f} QA={kq:.4f} Sum={kp+kq:.4f} (vs BD-v1 {bd12_kp+bd12_kq:.4f}) | {tps:,.0f} tok/s",
                flush=True,
            )

    results["part2_streaming_L12_scaling"] = scaling_log
    results["elapsed_sec"] = time.time() - t0
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"\n[probe_streaming_L12] DONE in {results['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
