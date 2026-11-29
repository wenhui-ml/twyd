#!/usr/bin/env python3
"""Measure the TRUE single-layer IID capacity floor of 4x OLMoE (L12, E=16, top-8)
AND export the zero-E2E native Tail-Aligned checkpoint `olmoe-blockdistill-e16-k8-tailM32`.

Part 1 (Export Native Tail-M32 on `olmoe-blockdistill-e16-k8`, ~60s):
  Trains `M = diag(d) + U @ V^T` (rank=32, 133K params) on 1.05M balanced tokens (Top-128 Teacher Logit KL),
  folds `W_head' = W_head @ M` 100% natively into `lm_head.weight`, saves `output/moe_lrc/olmoe-blockdistill-e16-k8-tailM32`.

Part 2 (True IID Scaling & Capacity Floor on L12, ~5 min):
  Collects 3.15M IID balanced tokens (6,144 sequences x 512, globally shuffled across all 6,144 docs!)
  and compares on exact 32+24 holdout Single-Layer Causal Swap KL (`T -> S[12]`):
    - BD-v1 L12 baseline (1.05M IID, 1800s): 0.2256
    - Arm A: 3.15M IID tokens, 2400 steps, lr=2e-4 cosine, tok_rel_mse (from Step-0)
    - Arm B: 3.15M IID tokens, 2400 steps, lr=4e-4 cosine, tok_rel_mse (from Step-0)
    - Arm C: 3.15M IID tokens, 1800 steps, lr=1.5e-4 cosine, warm-started from BD-v1 L12
    - Arm D (Mathematical Oracle): E=16, top-16 (all 16 active) on 3.15M IID -> isolates routing vs capacity wall!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.compress_moe_lrc import load_calib_batches
from scripts.explore_4x_math import eval_batches_ce_and_kl, load_sft_calib_batches
from scripts.probe_streaming_scaling_L12 import stream_balanced_token_batches
from twyd.moe_compress.adapters import OlmoeAdapter
from twyd.moe_compress.block_distill import fast_olmoe_block_forward


def train_l12_iid(
    init_mlp: nn.Module,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    steps: int,
    lr: float,
    top_k_override: int | None,
    device: torch.device,
) -> nn.Module:
    adapter = OlmoeAdapter()
    top_k = top_k_override if top_k_override is not None else adapter.get_top_k(init_mlp)
    norm_topk = adapter.get_norm_topk_prob(init_mlp)
    act_fn = init_mlp.experts.act_fn

    N = x_all.shape[0]
    g = torch.Generator().manual_seed(42)
    router_w = nn.Parameter(init_mlp.gate.weight.detach().to(device=device, dtype=torch.float32).clone())
    gate_up = nn.Parameter(init_mlp.experts.gate_up_proj.detach().to(device=device, dtype=torch.float32).clone())
    down_p = nn.Parameter(init_mlp.experts.down_proj.detach().to(device=device, dtype=torch.float32).clone())

    opt = torch.optim.AdamW([
        {"params": [gate_up, down_p], "lr": lr, "weight_decay": 1e-4},
        {"params": [router_w], "lr": lr * 2.0, "weight_decay": 0.0},
    ])
    base_lrs = [lr, lr * 2.0]
    bs = 4096
    order = torch.randperm(N, generator=g)
    cursor = 0

    for step in range(1, steps + 1):
        mult = float(step) / 60.0 if step <= 60 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 60) / max(steps - 60, 1))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        if cursor + bs > N:
            order = torch.randperm(N, generator=g)
            cursor = 0
        b_idx = order[cursor : cursor + bs]
        cursor += bs

        xb = x_all[b_idx].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        yb = y_all[b_idx].to(device=device, dtype=torch.float32, non_blocking=True)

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

    out_mlp = copy.deepcopy(init_mlp).cpu()
    with torch.no_grad():
        out_mlp.gate.weight.data.copy_(router_w.detach().cpu().to(torch.bfloat16))
        out_mlp.experts.gate_up_proj.data.copy_(gate_up.detach().cpu().to(torch.bfloat16))
        out_mlp.experts.down_proj.data.copy_(down_p.detach().cpu().to(torch.bfloat16))
        if top_k_override is not None:
            out_mlp.top_k = top_k_override
            if hasattr(out_mlp, "gate") and hasattr(out_mlp.gate, "top_k"):
                out_mlp.gate.top_k = top_k_override
    return out_mlp


def main() -> None:
    t0 = time.time()
    teacher_path = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
    step0_path = os.path.join(ROOT, "output/moe_lrc/olmoe-prog-bal-e16-k8")
    bd_path = os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8")
    tail_out_dir = os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8-tailM32")
    out_json = os.path.join(ROOT, "output/moe_lrc/probe_L12_true_floor.json")

    dev_t = torch.device("cuda:0")
    dev_s = torch.device("cuda:1")
    tok = AutoTokenizer.from_pretrained(teacher_path)

    prose_paths = [
        os.path.join(ROOT, "data/pt_knowledge.jsonl"),
        os.path.join(ROOT, "data/pt_cosmopedia_v3_pool.jsonl"),
        os.path.join(ROOT, "data/fw_score4_200M.jsonl"),
    ]
    sft_path = os.path.join(ROOT, "data/sft_cot_mix.jsonl")

    holdout_prose = load_calib_batches(tok, [os.path.join(ROOT, "data/fineweb_edu_holdout.jsonl")], num_seqs=32, seq_len=512, batch_size=2)
    holdout_qa = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=24, seq_len=512, batch_size=2, skip_rows=50000)

    load_kw = {"dtype": torch.bfloat16, "experts_implementation": "eager", "low_cpu_mem_usage": True}
    teacher = AutoModelForCausalLM.from_pretrained(teacher_path, device_map={"": "cuda:0"}, **load_kw).eval()
    student_bd = AutoModelForCausalLM.from_pretrained(bd_path, device_map={"": "cuda:1"}, **load_kw).eval()
    student_s0 = AutoModelForCausalLM.from_pretrained(step0_path, device_map={"": "cpu"}, **load_kw).eval()

    _, t_ppl_p, _, ref_prose = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0")
    _, t_ppl_q, _, ref_qa = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0")

    # =========================================================================
    # PART 1: Export Native `olmoe-blockdistill-e16-k8-tailM32` (1.05M balanced tokens)
    # =========================================================================
    print("=== PART 1: EXPORT NATIVE `olmoe-blockdistill-e16-k8-tailM32` ===", flush=True)
    zs_list, ti_list, tv_list = [], [], []
    with torch.no_grad():
        for b in stream_balanced_token_batches(tok, prose_paths, sft_path, seq_len=512, batch_size=8, max_batches=256):
            t_logits = teacher(input_ids=b.to(dev_t), use_cache=False).logits.float()
            tv, ti = torch.topk(t_logits, 128, dim=-1)
            ti_list.append(ti.to(torch.int32).cpu())
            tv_list.append(tv.to(torch.bfloat16).cpu())
            zs = student_bd.model(input_ids=b.to(dev_s), use_cache=False).last_hidden_state
            zs_list.append(zs.to(torch.bfloat16).cpu())

    H = student_bd.config.hidden_size
    orig_head = student_bd.lm_head.weight.detach().clone()
    rank = 32
    d_vec = nn.Parameter(torch.ones(H, device=dev_s, dtype=torch.float32))
    U = nn.Parameter(torch.zeros((H, rank), device=dev_s, dtype=torch.float32))
    V = nn.Parameter(torch.randn((H, rank), device=dev_s, dtype=torch.float32) * (1.0 / math.sqrt(H)))
    opt = torch.optim.AdamW([
        {"params": [d_vec], "lr": 1e-2, "weight_decay": 0.0},
        {"params": [U, V], "lr": 5e-4, "weight_decay": 1e-2},
    ])
    base_lrs = [1e-2, 5e-4]
    g = torch.Generator().manual_seed(42)
    for step in range(1, 501):
        mult = float(step) / 30.0 if step <= 30 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 30) / 470.0)))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        bi = int(torch.randint(0, len(zs_list), (1,), generator=g).item())
        zs = zs_list[bi].to(dev_s, dtype=torch.float32)
        ti = ti_list[bi].to(dev_s, dtype=torch.long)
        tv = tv_list[bi].to(dev_s, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        z_al = zs * d_vec + (zs @ V) @ U.T
        logits = F.linear(z_al.to(torch.bfloat16), orig_head).float()
        s_top = logits.gather(-1, ti)
        log_p_s = s_top - torch.logsumexp(logits, dim=-1, keepdim=True)
        p_t = F.softmax(tv, dim=-1)
        log_p_t = F.log_softmax(tv, dim=-1)
        loss = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        M = torch.diag(d_vec.detach()) + (U.detach() @ V.detach().T)
        student_bd.lm_head.weight.data.copy_(orig_head @ M.to(torch.bfloat16))
    _, t_pp, t_kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
    _, t_pq, t_kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
    print(f"[TAIL-M32 SAVED] Prose PPL={t_pp:.2f} KL={t_kp:.4f} | QA PPL={t_pq:.2f} KL={t_kq:.4f} | SumKL={t_kp+t_kq:.4f}", flush=True)
    os.makedirs(tail_out_dir, exist_ok=True)
    student_bd.save_pretrained(tail_out_dir, safe_serialization=True)
    tok.save_pretrained(tail_out_dir)

    bd_l12_cpu = copy.deepcopy(student_bd.model.layers[12].mlp).cpu()
    del zs_list, ti_list, tv_list, student_bd, orig_head
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: True IID 3.15M-Token Scaling & Capacity Ceiling on L12
    # =========================================================================
    print("\n=== PART 2: COLLECTING 3.15M IID BALANCED TOKENS (6,144 DOCS) FOR L12 ===", flush=True)
    target_l = 12
    n_batches = 768  # 768 * 8 * 512 = 3,145,728 tokens! (x+y bf16 = 25.8 GB CPU RAM)
    x_all = torch.empty((n_batches * 4096, H), dtype=torch.bfloat16, device="cpu")
    y_all = torch.empty((n_batches * 4096, H), dtype=torch.bfloat16, device="cpu")
    pid_t = torch.arange(512, device=dev_t).unsqueeze(0).expand(8, -1)

    t_cap = time.time()
    with torch.no_grad():
        for bi, b in enumerate(stream_balanced_token_batches(tok, prose_paths, sft_path, seq_len=512, batch_size=8, max_batches=n_batches)):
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
            s_i = bi * 4096
            x_all[s_i : s_i + 4096] = pre.reshape(-1, H).to("cpu", dtype=torch.bfloat16)
            y_all[s_i : s_i + 4096] = y_t.reshape(-1, H).to("cpu", dtype=torch.bfloat16)
    print(f"[capture] 3.15M IID tokens ready in {time.time() - t_cap:.1f}s", flush=True)

    t_l12_orig = teacher.model.layers[target_l].mlp
    s0_l12 = student_s0.model.layers[target_l].mlp
    arms = [
        ("A_3.15M_IID_2400s_lr2e4_k8", s0_l12, 2400, 2e-4, 8),
        ("B_3.15M_IID_2400s_lr4e4_k8", s0_l12, 2400, 4e-4, 8),
        ("C_3.15M_IID_warmBD_1800s_lr15e5_k8", bd_l12_cpu, 1800, 1.5e-4, 8),
        ("D_ORACLE_3.15M_IID_2400s_lr2e4_k16", s0_l12, 2400, 2e-4, 16),
    ]
    arm_res = {}
    for name, init_m, steps, lr, tk in arms:
        ta = time.time()
        cand = train_l12_iid(init_m, x_all, y_all, steps=steps, lr=lr, top_k_override=tk, device=dev_s)
        teacher.model.layers[target_l].mlp = cand.to(dev_t)
        _, pp, kp, _ = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0", ref_prose)
        _, pq, kq, _ = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0", ref_qa)
        teacher.model.layers[target_l].mlp = t_l12_orig
        del cand
        torch.cuda.empty_cache()
        arm_res[name] = {"prose_kl": kp, "qa_kl": kq, "sum_kl": kp + kq, "sec": time.time() - ta}
        print(f"  {name:36s} | Causal KL: Prose={kp:.4f} QA={kq:.4f} Sum={kp+kq:.4f} (vs BD-v1 0.2256) | {time.time()-ta:.1f}s", flush=True)

    rep = {
        "tail_m32": {"prose_ppl": t_pp, "prose_kl": t_kp, "qa_ppl": t_pq, "qa_kl": t_kq, "sum_kl": t_kp + t_kq, "out_dir": tail_out_dir},
        "l12_iid_floor": arm_res,
        "elapsed_sec": time.time() - t0,
    }
    json.dump(rep, open(out_json, "w"), indent=2)
    print(f"\n[probe_L12_floor] DONE in {rep['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
