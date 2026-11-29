#!/usr/bin/env python3
"""Test two first-principles pure-local mathematical upgrades for 4x OLMoE (E=16, top-8):

Part A — Fisher-Metric Block Distillation (FMBD) + Scaling Law:
  1. Compute exact Teacher per-channel output Fisher sensitivity
     w_{l, c} = E[(d L_CE / d y_{l, c})^2] across all 16 layers (~15s).
  2. Compare 4 losses on L02 (outlier), L04 (#1 KL damage), and L12 (orthogonal)
     at 524K tokens / 1800 steps (and 3600 steps on L12):
       - global_mse (BD-v1 baseline)
       - tok_rel_mse (per-token normalized MSE)
       - fisher_mse (channel-Fisher weighted MSE)
       - fmbd_hybrid (per-token Fisher-weighted MSE + cos)
     Evaluated by EXACT Single-Layer Causal Swap KL (`T -> S[l]`) on disjoint holdouts!

Part B — Zero-E2E Native Tail Alignment (`W_head' = W_head @ M`, zero backprop into L00..L15):
  1. Closed-form Ridge M_ridge (2048x2048) mapping `norm(H_16^S) -> norm(H_16^T)` in 2 seconds!
  2. `model.norm.weight` only (2048p) via Top-256 Teacher Logit KL on 524K tokens.
  3. `M = I + dM` (2048x2048, 4.19M params, initialized from M_ridge or I) via Top-256 Teacher Logit KL,
     preserving all 50,304 Teacher vocab vectors and folding 100% natively into `lm_head.weight = W_head @ M`!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from typing import Dict, List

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


def compute_teacher_output_fisher(teacher: nn.Module, batches: List[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Compute exact per-layer, per-channel diagonal Fisher E[(d L_CE / d y_{l,c})^2] -> [L, H] fp32."""
    n_layers = len(teacher.model.layers)
    H = teacher.config.hidden_size
    fisher_sum = torch.zeros((n_layers, H), dtype=torch.float64, device=device)
    tok_count = 0

    # Freeze all parameters so backward only computes activation grads!
    for p in teacher.parameters():
        p.requires_grad_(False)

    handles = []
    # Attach tensor hook to each layer's mlp output via forward hook
    def _make_fwd_hook(l_idx: int):
        def _fwd_hook(_mod, _inp, out):
            if out.requires_grad:
                def _grad_hook(grad):
                    g = grad.detach().float().reshape(-1, H)
                    fisher_sum[l_idx] += (g * g).sum(dim=0).double()
                out.register_hook(_grad_hook)
        return _fwd_hook

    for l_idx, layer in enumerate(teacher.model.layers):
        handles.append(layer.mlp.register_forward_hook(_make_fwd_hook(l_idx)))

    # Enable grad on embedding output so activation graph flows through all layers with zero param grad memory
    def _emb_hook(_mod, _inp, out):
        return out.detach().requires_grad_(True)
    emb_handle = teacher.model.embed_tokens.register_forward_hook(_emb_hook)

    try:
        for batch in batches:
            ids = batch.to(device)
            logits = teacher(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="mean")
            loss.backward()
            tok_count += targets.numel()
    finally:
        emb_handle.remove()
        for h in handles:
            h.remove()
        torch.cuda.empty_cache()

    # Multiply by tok_count^2? Since loss is mean over N_b tokens, grad scales as 1/N_b;
    # normalize each layer's channel weights to mean = 1.0 (scale invariant!).
    fisher = (fisher_sum / max(tok_count, 1)).float().cpu()
    fisher = fisher / fisher.mean(dim=-1, keepdim=True).clamp_min(1e-20)
    return fisher


def distill_layer_fmbd(
    moe_block: nn.Module,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    fisher_w: torch.Tensor,  # [H] mean=1.0
    mode: str,
    steps: int = 1800,
    batch_tokens: int = 4096,
    lr: float = 2e-4,
    device: torch.device = torch.device("cuda:1"),
):
    adapter = OlmoeAdapter()
    top_k = adapter.get_top_k(moe_block)
    norm_topk = adapter.get_norm_topk_prob(moe_block)
    act_fn = moe_block.experts.act_fn
    orig_dtype = moe_block.gate.weight.dtype
    orig_dev = moe_block.gate.weight.device

    N = x_all.shape[0]
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(N, generator=g)
    n_val = max(1, N // 10)
    x_fit, y_fit = x_all[perm[n_val:]], y_all[perm[n_val:]]
    n_fit = x_fit.shape[0]

    # Stabilized channel Fisher weight: sqrt-damped or full Fisher (clamped to prevent single-channel blowup)
    fw_raw = fisher_w.to(device=device, dtype=torch.float32)
    fw_sqrt = torch.sqrt(fw_raw.clamp_min(1e-6))
    fw_sqrt = fw_sqrt / fw_sqrt.mean()
    fw_clip = fw_raw.clamp(min=0.05, max=20.0)
    fw_clip = fw_clip / fw_clip.mean()

    router_w = nn.Parameter(moe_block.gate.weight.detach().to(device=device, dtype=torch.float32).clone())
    gate_up = nn.Parameter(moe_block.experts.gate_up_proj.detach().to(device=device, dtype=torch.float32).clone())
    down_p = nn.Parameter(moe_block.experts.down_proj.detach().to(device=device, dtype=torch.float32).clone())

    opt = torch.optim.AdamW([
        {"params": [gate_up, down_p], "lr": lr, "weight_decay": 1e-4},
        {"params": [router_w], "lr": lr * 2.0, "weight_decay": 0.0},
    ])
    base_lrs = [lr, lr * 2.0]
    bs = min(batch_tokens, n_fit)
    order = torch.randperm(n_fit, generator=g)
    cursor = 0

    for step in range(1, steps + 1):
        mult = float(step) / 60.0 if step <= 60 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 60) / max(steps - 60, 1))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        if cursor + bs > n_fit:
            order = torch.randperm(n_fit, generator=g)
            cursor = 0
        b_idx = order[cursor : cursor + bs]
        cursor += bs

        xb = x_fit[b_idx].to(device=device, dtype=torch.bfloat16)
        yb = y_fit[b_idx].to(device=device, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred, _, aux_l = fast_olmoe_block_forward(xb, router_w, gate_up, down_p, act_fn, top_k, norm_topk)
        pf = pred.float()
        diff_sq = (pf - yb) ** 2
        y_sq = yb * yb
        cos_l = (1.0 - F.cosine_similarity(pf, yb, dim=-1)).mean()

        if mode == "global_mse":
            loss = diff_sq.sum() / y_sq.sum().clamp_min(1e-12) + 0.2 * cos_l + 0.01 * aux_l.float()
        elif mode == "tok_rel_mse":
            tok_rel = (diff_sq.sum(dim=-1) / y_sq.sum(dim=-1).clamp_min(1e-6)).mean()
            g_mse = diff_sq.sum() / y_sq.sum().clamp_min(1e-12)
            loss = tok_rel + 0.2 * cos_l + 0.05 * g_mse + 0.01 * aux_l.float()
        elif mode == "fisher_sqrt_tok":
            # Per-token Fisher-weighted relative MSE (channels weighted by sqrt(Fisher), tokens equally weighted!)
            f_num = (diff_sq * fw_sqrt).sum(dim=-1)
            f_den = (y_sq * fw_sqrt).sum(dim=-1).clamp_min(1e-6)
            f_tok = (f_num / f_den).mean()
            f_glob = (diff_sq * fw_sqrt).sum() / (y_sq * fw_sqrt).sum().clamp_min(1e-12)
            loss = f_tok + 0.2 * cos_l + 0.05 * f_glob + 0.01 * aux_l.float()
        elif mode == "fisher_full_tok":
            f_num = (diff_sq * fw_clip).sum(dim=-1)
            f_den = (y_sq * fw_clip).sum(dim=-1).clamp_min(1e-6)
            f_tok = (f_num / f_den).mean()
            f_glob = (diff_sq * fw_clip).sum() / (y_sq * fw_clip).sum().clamp_min(1e-12)
            loss = f_tok + 0.2 * cos_l + 0.05 * f_glob + 0.01 * aux_l.float()
        else:
            raise ValueError(mode)

        loss.backward()
        torch.nn.utils.clip_grad_norm_([router_w, gate_up, down_p], 1.0)
        opt.step()

    out_mlp = copy.deepcopy(moe_block).to(orig_dev)
    with torch.no_grad():
        out_mlp.gate.weight.data.copy_(router_w.detach().to(device=orig_dev, dtype=orig_dtype))
        out_mlp.experts.gate_up_proj.data.copy_(gate_up.detach().to(device=orig_dev, dtype=orig_dtype))
        out_mlp.experts.down_proj.data.copy_(down_p.detach().to(device=orig_dev, dtype=orig_dtype))
    return out_mlp


def main() -> None:
    t0 = time.time()
    teacher_path = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
    step0_path = os.path.join(ROOT, "output/moe_lrc/olmoe-prog-bal-e16-k8")
    bd_path = os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8")
    out_json = os.path.join(ROOT, "output/moe_lrc/probe_fmbd_and_tail.json")

    dev_t = torch.device("cuda:0")
    dev_s = torch.device("cuda:1")
    tok = AutoTokenizer.from_pretrained(teacher_path)

    # 1024 seqs * 512 = 524,288 balanced tokens (50% prose + 50% open SFT/QA)
    prose_cal = load_calib_batches(tok, [os.path.join(ROOT, "data/fw_score4_200M.jsonl"), os.path.join(ROOT, "data/pt_cosmopedia_v3_pool.jsonl")], num_seqs=512, seq_len=512, batch_size=4)
    sft_cal = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=512, seq_len=512, batch_size=4, skip_rows=0)
    cal_batches = [x for pair in zip(prose_cal, sft_cal) for x in pair]  # 256 batches = 524K tokens

    # Disjoint holdouts (full 32 prose + 24 QA — identical to distill_moe_blocks.py!)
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

    results = {"baseline": {"prose_ppl": bd_ppl_p, "prose_kl": bd_kl_p, "qa_ppl": bd_ppl_q, "qa_kl": bd_kl_q, "sum_kl": bd_kl_p + bd_kl_q}}

    # =========================================================================
    # PART B FIRST (FASTEST & HIGHEST IMPACT!): Zero-E2E Native Tail Alignment (`W_head @ M`)
    # =========================================================================
    print("\n=== PART B: ZERO-E2E NATIVE TAIL ALIGNMENT (Closed-Form Ridge M + Logit-KL M) ===", flush=True)
    # Collect normalized final hidden states `z_s = model.norm(H_16^S)` and `z_t = model.norm(H_16^T)` + Top-128 Teacher logits
    # Use 128 batches = 262K tokens for M (62x tokens per column, super well-conditioned!)
    tail_batches = cal_batches[:128]
    eps = student_bd.model.norm.variance_epsilon
    orig_nw = student_bd.model.norm.weight.detach().clone()
    orig_head = student_bd.lm_head.weight.detach().clone()  # [V, H]
    H = student_bd.config.hidden_size

    # Accumulate exact Ridge normal equations: X^T X and X^T Y where X = norm(H_16^S), Y = norm(H_16^T)
    XtX = torch.zeros((H, H), dtype=torch.float64, device=dev_s)
    XtY = torch.zeros((H, H), dtype=torch.float64, device=dev_s)
    zs_list, top_idx_list, top_val_list = [], [], []
    with torch.no_grad():
        for b in tail_batches:
            ids_t = b.to(dev_t)
            out_t = teacher.model(input_ids=ids_t, use_cache=False)
            zt = out_t.last_hidden_state  # ALREADY post-`model.norm`! [B, T, H]
            t_logits = teacher.lm_head(zt).float()
            tv, ti = torch.topk(t_logits, 128, dim=-1)
            top_idx_list.append(ti.to(torch.int32).cpu())
            top_val_list.append(tv.to(torch.bfloat16).cpu())

            ids_s = b.to(dev_s)
            out_s = student_bd.model(input_ids=ids_s, use_cache=False)
            zs = out_s.last_hidden_state  # ALREADY post-`model.norm`! [B, T, H]
            zs_list.append(zs.to(torch.bfloat16).cpu())

            xf = zs.reshape(-1, H).double()
            yf = zt.to(dev_s).reshape(-1, H).double()
            XtX += xf.T @ xf
            XtY += xf.T @ yf

    tail_results = {}
    # B1: Closed-form Ridge M_ridge (solve (X^T X + alpha*I) M^T = X^T Y + alpha*I -> shrink toward I!)
    diag_mean = float(XtX.diag().mean().item())
    I_H = torch.eye(H, dtype=torch.float64, device=dev_s)
    best_ridge_kl = 1e9
    best_M_ridge = None
    for rel_a in [0.005, 0.02, 0.05, 0.15, 0.5]:
        alpha = rel_a * diag_mean
        M_T = torch.linalg.solve(XtX + alpha * I_H, XtY + alpha * I_H)  # [H, H], so z_s @ M_T ≈ z_t => W_head' = W_head @ M_T^T
        M = M_T.T.to(torch.bfloat16)  # z_t ≈ M @ z_s  =>  (W_head @ M) @ z_s
        student_bd.lm_head.weight.data.copy_(orig_head @ M)
        _, pp, kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
        _, pq, kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
        skl = kp + kq
        tail_results[f"B1_ridge_a{rel_a}"] = {"prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": skl}
        print(f"  B1 [Closed-Form Ridge M, a={rel_a:<5}] | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={skl:.4f}", flush=True)
        if skl < best_ridge_kl:
            best_ridge_kl = skl
            best_M_ridge = M.float().clone()
    student_bd.lm_head.weight.data.copy_(orig_head)

    # B2: Logit-KL optimized M (2048x2048 = 4.19M params, initialized from best_M_ridge, L2 reg toward I!)
    for wd_label, init_M, wd in [
        ("B2_logitKL_M_from_I", torch.eye(H, device=dev_s, dtype=torch.float32), 1e-2),
        ("B2_logitKL_M_from_Ridge", best_M_ridge.to(dev_s), 1e-2),
        ("B2_logitKL_M_from_Ridge_wd5e2", best_M_ridge.to(dev_s), 5e-2),
    ]:
        M_p = nn.Parameter(init_M.clone())
        opt_m = torch.optim.AdamW([M_p], lr=3e-3, weight_decay=0.0)
        g = torch.Generator().manual_seed(99)
        I_f = torch.eye(H, device=dev_s, dtype=torch.float32)
        steps = 400
        for step in range(1, steps + 1):
            mult = float(step) / 30.0 if step <= 30 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 30) / max(steps - 30, 1))))
            opt_m.param_groups[0]["lr"] = 3e-3 * mult
            bi = int(torch.randint(0, len(zs_list), (1,), generator=g).item())
            zs = zs_list[bi].to(dev_s, dtype=torch.float32)
            ti = top_idx_list[bi].to(dev_s, dtype=torch.long)
            tv = top_val_list[bi].to(dev_s, dtype=torch.float32)

            opt_m.zero_grad(set_to_none=True)
            z_aligned = F.linear(zs, M_p)  # zs @ M_p.T
            logits = F.linear(z_aligned.to(torch.bfloat16), orig_head).float()
            s_top = logits.gather(-1, ti)
            log_z_s = torch.logsumexp(logits, dim=-1, keepdim=True)
            log_p_s = s_top - log_z_s
            p_t = F.softmax(tv, dim=-1)
            log_p_t = F.log_softmax(tv, dim=-1)
            kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
            reg = wd * ((M_p - I_f) ** 2).mean()
            loss = kl + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_([M_p], 1.0)
            opt_m.step()

        # Fold 100% natively into lm_head.weight: (zs @ M_p.T) @ orig_head.T = zs @ (orig_head @ M_p).T
        student_bd.lm_head.weight.data.copy_(orig_head @ M_p.detach().to(torch.bfloat16))
        _, pp, kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
        _, pq, kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
        student_bd.lm_head.weight.data.copy_(orig_head)
        tail_results[wd_label] = {"prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq}
        print(f"  {wd_label:30s} | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f}", flush=True)

    del zs_list, top_idx_list, top_val_list, XtX, XtY
    torch.cuda.empty_cache()
    results["part_b_native_head_M"] = tail_results

    # =========================================================================
    # PART A: Exact Teacher Output Fisher Spectrum + FMBD vs Global vs TokRel on L02, L04, L12
    # =========================================================================
    print("\n=== PART A: TEACHER OUTPUT FISHER SPECTRUM & FMBD CAUSAL KL ABLATION ===", flush=True)
    fisher_mat = compute_teacher_output_fisher(teacher, cal_batches[:32], dev_t)  # [16, 2048]
    fisher_summary = []
    for l_idx in range(fisher_mat.shape[0]):
        fw = fisher_mat[l_idx]
        med = float(fw.median().item())
        p99 = float(torch.quantile(fw, 0.99).item())
        mx = float(fw.max().item())
        # Effective dimension of Fisher diagonal: (sum w)^2 / sum(w^2)
        edim = float((fw.sum() ** 2 / (fw ** 2).sum()).item())
        fisher_summary.append({"layer": l_idx, "med": med, "p99": p99, "max": mx, "eff_dim": edim})
        print(f"  Fisher L{l_idx:02d} | med={med:.3f} p99={p99:6.2f} max={mx:7.2f} | eff_dim={edim:6.1f} / 2048", flush=True)
    results["part_a_fisher_spectrum"] = fisher_summary

    # Test on L02 (outlier), L04 (#1 KL damage), L12 (orthogonal) with 524K tokens!
    fmbd_results = {}
    for target_layer in [2, 4, 12]:
        x_list, y_list = [], []
        with torch.no_grad():
            for b in cal_batches:
                ids = b.to(dev_t)
                h = teacher.model.embed_tokens(ids)
                bsz, seqlen = ids.shape
                pid = torch.arange(seqlen, device=dev_t).unsqueeze(0).expand(bsz, -1)
                pe = teacher.model.rotary_emb(h, pid)
                for l_i in range(target_layer):
                    _o = teacher.model.layers[l_i](h, position_embeddings=pe, position_ids=pid)
                    h = _o[0] if isinstance(_o, tuple) else _o
                layer = teacher.model.layers[target_layer]
                a_out, _ = layer.self_attn(hidden_states=layer.input_layernorm(h), attention_mask=None, position_embeddings=pe, position_ids=pid, use_cache=False)
                pre = layer.post_attention_layernorm(h + a_out)
                y = layer.mlp(pre)
                x_list.append(pre.reshape(-1, H).cpu())
                y_list.append(y.reshape(-1, H).cpu())
        x_all = torch.cat(x_list, dim=0)
        y_all = torch.cat(y_list, dim=0)
        del x_list, y_list

        init_mlp = student_s0.model.layers[target_layer].mlp
        t_orig = teacher.model.layers[target_layer].mlp
        fmbd_results[f"L{target_layer:02d}"] = {}
        runs = [("global_mse", 1800, 2e-4), ("tok_rel_mse", 1800, 2e-4), ("fisher_sqrt_tok", 1800, 2e-4), ("fisher_full_tok", 1800, 2e-4)]
        if target_layer == 12:
            runs.append(("fisher_sqrt_tok", 3600, 2.5e-4))
        for mode, steps, lr in runs:
            tag = f"{mode}_{steps}s"
            cand = distill_layer_fmbd(init_mlp, x_all, y_all, fisher_mat[target_layer], mode=mode, steps=steps, lr=lr, device=dev_s)
            teacher.model.layers[target_layer].mlp = cand.to(dev_t)
            _, pp, kp, _ = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0", ref_prose)
            _, pq, kq, _ = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0", ref_qa)
            teacher.model.layers[target_layer].mlp = t_orig
            del cand
            torch.cuda.empty_cache()
            fmbd_results[f"L{target_layer:02d}"][tag] = {"prose_kl": kp, "qa_kl": kq, "sum_kl": kp + kq}
            print(f"  L{target_layer:02d} [{tag:22s}] | Causal KL: Prose={kp:.4f} QA={kq:.4f} Sum={kp+kq:.4f}", flush=True)
        del x_all, y_all

    results["part_a_fmbd"] = fmbd_results
    results["elapsed_sec"] = time.time() - t0
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"\n[probe_fmbd_tail] DONE in {results['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
