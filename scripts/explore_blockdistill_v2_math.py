#!/usr/bin/env python3
"""Fast, Surgical 4-Hypothesis Mathematical Ablation for BlockDistill v2 (4x OLMoE E=16, top-8).

Tests on REAL tensors & exact holdout Prose/QA PPL + KL (no full E2E backprop):
  H0: Token-norm outlier forensics across L00..L15 (why did L02 have MSE=0.0034 yet KL damage=0.2045?!)
  H1: Per-Token Normalized MSE (`tok_rel_mse`) vs Global `rel_mse` on outlier layer L02 & orthogonal layer L12
      -> measured by EXACT causal single-layer swap KL (`T -> S[l]`)!
  H2: True Teacher Trajectory Target `H_{l+1}^(T)` + Full Transformer Block (`Attn + LN + MoE`) vs MoE-only
      on Student's drifted inputs at L12 & L14 -> measured by `H_traj_MSE`, `H_traj_cos`, AND actual `SumKL`!
  H3: Zero-E2E Tail Alignment on `olmoe-blockdistill-e16-k8`:
      (3a) Scalar `model.norm` temperature scaling
      (3b) Per-channel `model.norm.weight` (2048 params) Top-256 Teacher Logit KL
      (3c) Final-Layer `L15 (Attn+LN+MoE) + model.norm` Top-256 Teacher Logit KL (1 layer only, <3 GB VRAM)
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from typing import List, Tuple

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


def distill_single_mlp_custom(
    moe_block: nn.Module,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    mode: str,
    steps: int = 800,
    batch_tokens: int = 4096,
    lr: float = 2e-4,
    device: torch.device = torch.device("cuda:1"),
):
    """Distill one MoE block with a chosen loss mode:
      - 'global_mse': v1 baseline (global rel_mse + 0.2*cos + 0.01*aux)
      - 'tok_rel_mse': per-token normalized rel_mse + 0.2*cos + 0.05*global_mse + 0.01*aux
      - 'tok_rel_norm': tok_rel_mse + 0.2*cos + 0.1*norm_match + 0.05*global_mse + 0.01*aux
    """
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
    x_val, y_val = x_all[perm[:n_val]], y_all[perm[:n_val]]
    n_fit = x_fit.shape[0]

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
        mult = float(step) / 40.0 if step <= 40 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 40) / max(steps - 40, 1))))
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
        y_sq = (yb * yb)
        global_mse = diff_sq.sum() / y_sq.sum().clamp_min(1e-12)
        cos_l = (1.0 - F.cosine_similarity(pf, yb, dim=-1)).mean()
        tok_rel = (diff_sq.sum(dim=-1) / y_sq.sum(dim=-1).clamp_min(1e-6)).mean()

        if mode == "global_mse":
            loss = global_mse + 0.2 * cos_l + 0.01 * aux_l.float()
        elif mode == "tok_rel_mse":
            loss = tok_rel + 0.2 * cos_l + 0.05 * global_mse + 0.01 * aux_l.float()
        elif mode == "tok_rel_norm":
            pn = pf.norm(dim=-1)
            yn = yb.norm(dim=-1).clamp_min(1e-6)
            norm_l = (((pn - yn) / yn) ** 2).mean()
            loss = tok_rel + 0.2 * cos_l + 0.15 * norm_l + 0.05 * global_mse + 0.01 * aux_l.float()
        else:
            raise ValueError(mode)

        loss.backward()
        torch.nn.utils.clip_grad_norm_([router_w, gate_up, down_p], 1.0)
        opt.step()

    # Eval on x_val
    with torch.no_grad():
        g_err = g_ref = tok_err = cos_sum = 0.0
        for s in range(0, x_val.shape[0], 4096):
            xb = x_val[s:s+4096].to(device=device, dtype=torch.bfloat16)
            yb = y_val[s:s+4096].to(device=device, dtype=torch.float32)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred, _, _ = fast_olmoe_block_forward(xb, router_w, gate_up, down_p, act_fn, top_k, norm_topk)
            pf = pred.float()
            g_err += float(((pf - yb) ** 2).sum().item())
            g_ref += float((yb * yb).sum().item())
            tok_err += float((((pf - yb) ** 2).sum(dim=-1) / (yb * yb).sum(dim=-1).clamp_min(1e-6)).sum().item())
            cos_sum += float(F.cosine_similarity(pf, yb, dim=-1).sum().item())
        val_gmse = g_err / max(g_ref, 1e-12)
        val_tmse = tok_err / x_val.shape[0]
        val_cosd = 1.0 - cos_sum / x_val.shape[0]

    out_mlp = copy.deepcopy(moe_block).to(orig_dev)
    with torch.no_grad():
        out_mlp.gate.weight.data.copy_(router_w.detach().to(device=orig_dev, dtype=orig_dtype))
        out_mlp.experts.gate_up_proj.data.copy_(gate_up.detach().to(device=orig_dev, dtype=orig_dtype))
        out_mlp.experts.down_proj.data.copy_(down_p.detach().to(device=orig_dev, dtype=orig_dtype))
    return out_mlp, {"val_global_mse": val_gmse, "val_tok_rel_mse": val_tmse, "val_cos_dist": val_cosd}


def fast_olmoe_decoder_layer_forward(
    layer: nn.Module,
    h: torch.Tensor,
    pos_emb: Tuple[torch.Tensor, torch.Tensor],
    pos_ids: torch.Tensor,
    router_w: torch.Tensor,
    gate_up: torch.Tensor,
    down_p: torch.Tensor,
    top_k: int,
    norm_topk: bool,
):
    """Differentiable full Transformer decoder layer (Attn + LNs + fast single-argsort MoE)."""
    residual = h
    normed = layer.input_layernorm(h)
    attn_out, _ = layer.self_attn(
        hidden_states=normed,
        position_embeddings=pos_emb,
        attention_mask=None,
        position_ids=pos_ids,
        use_cache=False,
    )
    h_mid = residual + attn_out
    pre_mlp = layer.post_attention_layernorm(h_mid)
    bsz, seqlen, dim = pre_mlp.shape
    moe_flat, _, aux_l = fast_olmoe_block_forward(
        pre_mlp.reshape(-1, dim), router_w, gate_up, down_p, layer.mlp.experts.act_fn, top_k, norm_topk
    )
    h_out = h_mid + moe_flat.reshape(bsz, seqlen, dim)
    return h_out, aux_l


def main() -> None:
    t0 = time.time()
    teacher_path = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
    step0_path = os.path.join(ROOT, "output/moe_lrc/olmoe-prog-bal-e16-k8")
    bd_path = os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8")
    out_json = os.path.join(ROOT, "output/moe_lrc/explore_blockdistill_v2_math.json")

    dev_t = torch.device("cuda:0")
    dev_s = torch.device("cuda:1")
    tok = AutoTokenizer.from_pretrained(teacher_path)

    # Balanced calibration set (256 seqs * 512 = 131K tokens — fast yet rich!)
    prose_cal = load_calib_batches(tok, [os.path.join(ROOT, "data/fw_score4_200M.jsonl"), os.path.join(ROOT, "data/pt_cosmopedia_v3_pool.jsonl")], num_seqs=128, seq_len=512, batch_size=4)
    sft_cal = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=128, seq_len=512, batch_size=4, skip_rows=0)
    cal_batches = [x for pair in zip(prose_cal, sft_cal) for x in pair]  # 64 batches of [4, 512]

    # Disjoint holdouts
    holdout_prose = load_calib_batches(tok, [os.path.join(ROOT, "data/fineweb_edu_holdout.jsonl")], num_seqs=24, seq_len=512, batch_size=2)
    holdout_qa = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=18, seq_len=512, batch_size=2, skip_rows=50000)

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
    # H0: Outlier Token Norm Distribution across L00..L15 of Teacher MoE outputs
    # =========================================================================
    print("\n=== H0: TEACHER MoE OUTPUT TOKEN-NORM OUTLIER FORENSICS ===", flush=True)
    outlier_stats = []
    with torch.no_grad():
        sample_batches = cal_batches[:8]  # 32 seqs = 16,384 tokens
        hs = [teacher.model.embed_tokens(b.to(dev_t)) for b in sample_batches]
        bsz, seqlen = sample_batches[0].shape
        pid = torch.arange(seqlen, device=dev_t).unsqueeze(0).expand(bsz, -1)
        pe = teacher.model.rotary_emb(hs[0], pid)
        for l_idx, layer in enumerate(teacher.model.layers):
            norms = []
            new_hs = []
            for h in hs:
                res = h
                a_out, _ = layer.self_attn(hidden_states=layer.input_layernorm(h), attention_mask=None, position_embeddings=pe, position_ids=pid, use_cache=False)
                h_mid = res + a_out
                y = layer.mlp(layer.post_attention_layernorm(h_mid))
                norms.append(y.float().norm(dim=-1).reshape(-1).cpu())
                new_hs.append(h_mid + y)
            hs = new_hs
            n_all = torch.cat(norms)
            med = float(n_all.median().item())
            p99 = float(torch.quantile(n_all, 0.99).item())
            mx = float(n_all.max().item())
            # Fraction of sum(y^2) coming from top 1% tokens!
            sq = n_all ** 2
            top1_k = max(1, len(sq) // 100)
            top1_energy = float(torch.topk(sq, top1_k).values.sum().item() / sq.sum().item())
            outlier_stats.append({"layer": l_idx, "med": med, "p99": p99, "max": mx, "max_over_med": mx / max(med, 1e-6), "top1pct_energy_frac": top1_energy})
            print(f"  L{l_idx:02d} | med={med:6.2f} p99={p99:7.2f} max={mx:8.2f} (max/med={mx/max(med,1e-6):6.1f}x) | top-1% tokens energy share = {100*top1_energy:5.1f}%", flush=True)
    results["h0_outliers"] = outlier_stats

    # =========================================================================
    # H1: Per-Token Normalized Loss vs Global MSE on L02 (outlier) & L12 (orthogonal)
    # =========================================================================
    print("\n=== H1: PER-TOKEN NORMALIZED LOSS vs GLOBAL MSE (Causal Single-Layer KL) ===", flush=True)
    h1_results = {}
    for target_layer in [2, 4, 12]:
        # Capture exact teacher inputs X_l and outputs Y_l on 64 batches (131K tokens)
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
                x_list.append(pre.reshape(-1, pre.size(-1)).cpu())
                y_list.append(y.reshape(-1, y.size(-1)).cpu())
        x_all = torch.cat(x_list, dim=0)
        y_all = torch.cat(y_list, dim=0)
        del x_list, y_list

        init_mlp = student_s0.model.layers[target_layer].mlp
        h1_results[f"L{target_layer:02d}"] = {}
        t_orig = teacher.model.layers[target_layer].mlp
        for mode in ["global_mse", "tok_rel_mse", "tok_rel_norm"]:
            cand_mlp, st = distill_single_mlp_custom(init_mlp, x_all, y_all, mode=mode, steps=900, lr=2e-4, device=dev_s)
            teacher.model.layers[target_layer].mlp = cand_mlp.to(dev_t)
            _, pp, kp, _ = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0", ref_prose)
            _, pq, kq, _ = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0", ref_qa)
            teacher.model.layers[target_layer].mlp = t_orig
            del cand_mlp
            torch.cuda.empty_cache()
            rec = {**st, "prose_kl": kp, "qa_kl": kq, "sum_kl": kp + kq}
            h1_results[f"L{target_layer:02d}"][mode] = rec
            print(
                f"  L{target_layer:02d} [{mode:12s}] | val_gMSE={st['val_global_mse']:.4f} val_tMSE={st['val_tok_rel_mse']:.4f} "
                f"cosD={st['val_cos_dist']:.4f} | Causal KL: Prose={kp:.4f} QA={kq:.4f} Sum={kp+kq:.4f}",
                flush=True,
            )
        del x_all, y_all
    results["h1_loss_ablation"] = h1_results

    # =========================================================================
    # H2: Full Transformer Block (`Attn+LN+MoE`) vs MoE-only on True Trajectory H_{l+1}^(T) at L14
    # =========================================================================
    print("\n=== H2: FULL BLOCK (Attn+LN+MoE) vs MoE-ONLY ON TRUE TRAJECTORY H_{15}^(T) AT L14 ===", flush=True)
    target_l = 14
    # Collect Student's drifted input H_14^(S) and Teacher's true output H_15^(T) on 64 batches
    hs_in_list, ht_out_list, pre_s_list, y_loc_list = [], [], [], []
    with torch.no_grad():
        for b in cal_batches:
            # Teacher trajectory up to output of L14 (= H_15^T)
            ids_t = b.to(dev_t)
            ht = teacher.model.embed_tokens(ids_t)
            bsz, seqlen = ids_t.shape
            pid_t = torch.arange(seqlen, device=dev_t).unsqueeze(0).expand(bsz, -1)
            pe_t = teacher.model.rotary_emb(ht, pid_t)
            for l_i in range(target_l + 1):
                _o = teacher.model.layers[l_i](ht, position_embeddings=pe_t, position_ids=pid_t)
                ht = _o[0] if isinstance(_o, tuple) else _o
            ht_out_list.append(ht.cpu())

            # Student (BlockDistill-v1) input entering L14 (= H_14^S)
            ids_s = b.to(dev_s)
            hs = student_bd.model.embed_tokens(ids_s)
            pid_s = torch.arange(seqlen, device=dev_s).unsqueeze(0).expand(bsz, -1)
            pe_s = student_bd.model.rotary_emb(hs, pid_s)
            for l_i in range(target_l):
                _o = student_bd.model.layers[l_i](hs, position_embeddings=pe_s, position_ids=pid_s)
                hs = _o[0] if isinstance(_o, tuple) else _o
            hs_in_list.append(hs.cpu())

    n_b = len(hs_in_list)  # 64 batches
    val_b = 6
    fit_b = n_b - val_b
    adapter = OlmoeAdapter()

    h2_results = {}
    for arm in ["moe_only_traj", "full_block_traj"]:
        layer_cand = copy.deepcopy(student_bd.model.layers[target_l]).to(dev_s)
        top_k = adapter.get_top_k(layer_cand.mlp)
        norm_topk = adapter.get_norm_topk_prob(layer_cand.mlp)

        router_w = nn.Parameter(layer_cand.mlp.gate.weight.detach().float().clone())
        gate_up = nn.Parameter(layer_cand.mlp.experts.gate_up_proj.detach().float().clone())
        down_p = nn.Parameter(layer_cand.mlp.experts.down_proj.detach().float().clone())

        param_groups = [
            {"params": [gate_up, down_p], "lr": 1.5e-4, "weight_decay": 1e-4},
            {"params": [router_w], "lr": 3e-4, "weight_decay": 0.0},
        ]
        attn_params = []
        if arm == "full_block_traj":
            for n_p, p in layer_cand.named_parameters():
                if not n_p.startswith("mlp."):
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    attn_params.append(p)
                else:
                    p.requires_grad_(False)
            param_groups.append({"params": attn_params, "lr": 1.5e-4, "weight_decay": 1e-4})
        else:
            for p in layer_cand.parameters():
                p.requires_grad_(False)

        opt = torch.optim.AdamW(param_groups)
        base_lrs = [pg["lr"] for pg in param_groups]
        steps = 450
        pid_s = torch.arange(512, device=dev_s).unsqueeze(0).expand(4, -1)
        pe_s = student_bd.model.rotary_emb(hs_in_list[0].to(dev_s, dtype=torch.bfloat16), pid_s)
        g = torch.Generator().manual_seed(123)

        for step in range(1, steps + 1):
            mult = float(step) / 30.0 if step <= 30 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 30) / max(steps - 30, 1))))
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            bi = int(torch.randint(0, fit_b, (1,), generator=g).item())
            hin = hs_in_list[bi].to(dev_s, dtype=torch.bfloat16)
            htgt = ht_out_list[bi].to(dev_s, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                hout, aux_l = fast_olmoe_decoder_layer_forward(layer_cand, hin, pe_s, pid_s, router_w, gate_up, down_p, top_k, norm_topk)
            hf = hout.float()
            # Per-token trajectory rel MSE + cosine + delta rel MSE
            diff_sq = ((hf - htgt) ** 2).sum(dim=-1)
            t_sq = (htgt ** 2).sum(dim=-1).clamp_min(1e-6)
            tok_mse = (diff_sq / t_sq).mean()
            cos_l = (1.0 - F.cosine_similarity(hf, htgt, dim=-1)).mean()
            loss = tok_mse + 0.3 * cos_l + 0.01 * aux_l.float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([router_w, gate_up, down_p] + attn_params, 1.0)
            opt.step()

        # Copy trained weights back into layer_cand in bf16
        with torch.no_grad():
            layer_cand.to(dtype=torch.bfloat16)
            layer_cand.mlp.gate.weight.data.copy_(router_w.detach().to(torch.bfloat16))
            layer_cand.mlp.experts.gate_up_proj.data.copy_(gate_up.detach().to(torch.bfloat16))
            layer_cand.mlp.experts.down_proj.data.copy_(down_p.detach().to(torch.bfloat16))

        # Eval H_traj_MSE on held-out val batches + actual model Holdout Prose/QA KL
        with torch.no_grad():
            sq_e = sq_r = c_s = 0.0
            for bi in range(fit_b, n_b):
                hin = hs_in_list[bi].to(dev_s, dtype=torch.bfloat16)
                htgt = ht_out_list[bi].to(dev_s, dtype=torch.float32)
                _o = layer_cand(hin, position_embeddings=pe_s, position_ids=pid_s)
                hout = (_o[0] if isinstance(_o, tuple) else _o).float()
                sq_e += float(((hout - htgt) ** 2).sum().item())
                sq_r += float((htgt ** 2).sum().item())
                c_s += float(F.cosine_similarity(hout, htgt, dim=-1).mean().item())
            v_mse = sq_e / max(sq_r, 1e-12)
            v_cos = c_s / val_b

        orig_l = student_bd.model.layers[target_l]
        student_bd.model.layers[target_l] = layer_cand
        _, pp, kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
        _, pq, kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
        student_bd.model.layers[target_l] = orig_l
        del layer_cand
        torch.cuda.empty_cache()

        h2_results[arm] = {"val_H_traj_mse": v_mse, "val_H_traj_cos": v_cos, "prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq}
        print(
            f"  L14 [{arm:16s}] | val H_traj_MSE={v_mse:.4f} cos={v_cos:.4f} | "
            f"Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f} (vs base {bd_kl_p+bd_kl_q:.4f})",
            flush=True,
        )
    del hs_in_list, ht_out_list
    results["h2_fullblock_traj"] = h2_results

    # =========================================================================
    # H3: Zero-E2E Tail Alignment (3b: Per-Channel model.norm, 3c: L15 + model.norm Top-256 Logit KL)
    # =========================================================================
    print("\n=== H3: ZERO-E2E TAIL LOGIT-KL ALIGNMENT (NO BACKPROP THROUGH L00..L14!) ===", flush=True)
    # Cache H_15^(S) (input to L15), H_16^(S) (input to model.norm), and Teacher Top-256 logits on cal_batches
    h15_s_list, h16_s_list, top_idx_list, top_val_list = [], [], [], []
    with torch.no_grad():
        for b in cal_batches:
            ids_t = b.to(dev_t)
            t_logits = teacher(input_ids=ids_t, use_cache=False).logits.float()
            tv, ti = torch.topk(t_logits, 256, dim=-1)
            top_idx_list.append(ti.to(torch.int32).cpu())
            top_val_list.append(tv.to(torch.bfloat16).cpu())

            ids_s = b.to(dev_s)
            hs = student_bd.model.embed_tokens(ids_s)
            bsz, seqlen = ids_s.shape
            pid_s = torch.arange(seqlen, device=dev_s).unsqueeze(0).expand(bsz, -1)
            pe_s = student_bd.model.rotary_emb(hs, pid_s)
            for l_i in range(15):
                _o = student_bd.model.layers[l_i](hs, position_embeddings=pe_s, position_ids=pid_s)
                hs = _o[0] if isinstance(_o, tuple) else _o
            h15_s_list.append(hs.cpu())
            _o16 = student_bd.model.layers[15](hs, position_embeddings=pe_s, position_ids=pid_s)
            h16 = _o16[0] if isinstance(_o16, tuple) else _o16
            h16_s_list.append(h16.cpu())

    h3_results = {}
    lm_head_w = student_bd.lm_head.weight.detach()  # frozen bf16 [V, H]

    # (3b) Per-channel model.norm.weight only (2048 params!)
    norm_w = nn.Parameter(student_bd.model.norm.weight.detach().float().clone())
    opt_n = torch.optim.AdamW([norm_w], lr=2e-2, weight_decay=0.0)
    eps = student_bd.model.norm.variance_epsilon
    g = torch.Generator().manual_seed(7)
    for step in range(1, 251):
        bi = int(torch.randint(0, len(h16_s_list), (1,), generator=g).item())
        h16 = h16_s_list[bi].to(dev_s, dtype=torch.float32)
        ti = top_idx_list[bi].to(dev_s, dtype=torch.long)
        tv = top_val_list[bi].to(dev_s, dtype=torch.float32)
        opt_n.zero_grad(set_to_none=True)
        var = h16.pow(2).mean(-1, keepdim=True)
        hn = (h16 * torch.rsqrt(var + eps)) * norm_w
        logits = F.linear(hn.to(torch.bfloat16), lm_head_w).float()
        s_top = logits.gather(-1, ti)
        # Top-256 soft KL (exact log-sum-exp denominator!)
        log_z_s = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_p_s = s_top - log_z_s
        p_t = F.softmax(tv, dim=-1)
        log_p_t = F.log_softmax(tv, dim=-1)
        loss = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
        loss.backward()
        opt_n.step()

    orig_nw = student_bd.model.norm.weight.data.clone()
    student_bd.model.norm.weight.data.copy_(norm_w.detach().to(torch.bfloat16))
    _, pp, kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
    _, pq, kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
    student_bd.model.norm.weight.data.copy_(orig_nw)
    h3_results["3b_norm_only_2048p"] = {"prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq}
    print(f"  3b [model.norm only, 2048p] | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f}", flush=True)

    # (3c) L15 (Full Block: Attn+LN+MoE) + model.norm Top-256 Teacher Logit KL (1 layer only, ZERO backprop into L00..L14!)
    l15_cand = copy.deepcopy(student_bd.model.layers[15]).to(dev_s)
    top_k = adapter.get_top_k(l15_cand.mlp)
    norm_topk = adapter.get_norm_topk_prob(l15_cand.mlp)
    router_w = nn.Parameter(l15_cand.mlp.gate.weight.detach().float().clone())
    gate_up = nn.Parameter(l15_cand.mlp.experts.gate_up_proj.detach().float().clone())
    down_p = nn.Parameter(l15_cand.mlp.experts.down_proj.detach().float().clone())
    norm_w2 = nn.Parameter(orig_nw.float().clone())
    attn_p = []
    for n_p, p in l15_cand.named_parameters():
        if not n_p.startswith("mlp."):
            p.data = p.data.float()
            p.requires_grad_(True)
            attn_p.append(p)
        else:
            p.requires_grad_(False)

    opt_l15 = torch.optim.AdamW([
        {"params": [gate_up, down_p], "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": [router_w], "lr": 3e-4, "weight_decay": 0.0},
        {"params": attn_p, "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": [norm_w2], "lr": 1e-2, "weight_decay": 0.0},
    ])
    base_lrs = [pg["lr"] for pg in opt_l15.param_groups]
    pid_s = torch.arange(512, device=dev_s).unsqueeze(0).expand(4, -1)
    pe_s = student_bd.model.rotary_emb(h15_s_list[0].to(dev_s, dtype=torch.bfloat16), pid_s)
    steps = 450
    for step in range(1, steps + 1):
        mult = float(step) / 30.0 if step <= 30 else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 30) / max(steps - 30, 1))))
        for pg, blr in zip(opt_l15.param_groups, base_lrs):
            pg["lr"] = blr * mult
        bi = int(torch.randint(0, len(h15_s_list), (1,), generator=g).item())
        h15 = h15_s_list[bi].to(dev_s, dtype=torch.bfloat16)
        ti = top_idx_list[bi].to(dev_s, dtype=torch.long)
        tv = top_val_list[bi].to(dev_s, dtype=torch.float32)

        opt_l15.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            h16, aux_l = fast_olmoe_decoder_layer_forward(l15_cand, h15, pe_s, pid_s, router_w, gate_up, down_p, top_k, norm_topk)
        h16f = h16.float()
        var = h16f.pow(2).mean(-1, keepdim=True)
        hn = (h16f * torch.rsqrt(var + eps)) * norm_w2
        logits = F.linear(hn.to(torch.bfloat16), lm_head_w).float()
        s_top = logits.gather(-1, ti)
        log_z_s = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_p_s = s_top - log_z_s
        p_t = F.softmax(tv, dim=-1)
        log_p_t = F.log_softmax(tv, dim=-1)
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
        loss = kl + 0.01 * aux_l.float()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([router_w, gate_up, down_p, norm_w2] + attn_p, 1.0)
        opt_l15.step()

    with torch.no_grad():
        l15_cand.to(dtype=torch.bfloat16)
        l15_cand.mlp.gate.weight.data.copy_(router_w.detach().to(torch.bfloat16))
        l15_cand.mlp.experts.gate_up_proj.data.copy_(gate_up.detach().to(torch.bfloat16))
        l15_cand.mlp.experts.down_proj.data.copy_(down_p.detach().to(torch.bfloat16))
    orig_l15 = student_bd.model.layers[15]
    student_bd.model.layers[15] = l15_cand
    student_bd.model.norm.weight.data.copy_(norm_w2.detach().to(torch.bfloat16))
    _, pp, kp, _ = eval_batches_ce_and_kl(student_bd, holdout_prose, "cuda:1", ref_prose)
    _, pq, kq, _ = eval_batches_ce_and_kl(student_bd, holdout_qa, "cuda:1", ref_qa)
    student_bd.model.layers[15] = orig_l15
    student_bd.model.norm.weight.data.copy_(orig_nw)
    h3_results["3c_L15_fullblock_plus_norm_logitKL"] = {"prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq}
    print(f"  3c [L15 FullBlock+norm LogitKL] | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f}", flush=True)

    results["h3_tail_alignment"] = h3_results
    results["elapsed_sec"] = time.time() - t0
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"\n[explore_v2] DONE in {results['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
