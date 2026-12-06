#!/usr/bin/env python3
"""First-Principles Mathematical Showdown: New Road A (Cross-Expert Wide-Expert Neuron Consolidation)
vs Traditional LRC Expert Pruning — 100% Native `OlmoeForCausalLM` at Matched Parameter & FLOP Budgets!

Compares on exact 16-layer OLMoE-1B-7B-0125-Instruct (64 x d_ff=1024, top-8, 6.92B) with balanced
Prose/Knowledge + Open QA calibration (131K tokens) and disjoint 32-Prose + 24-QA holdout:
  - Baseline LRC 2x     : E=32, d_ff=1024, top-8 (3.70B total, 1.3B active) — deletes 32 whole experts
  - Wide-A1 (Iso-2x)    : E=16, d_ff=2048, top-4 (3.70B total, 1.3B active) — merges 64->16 wide experts
  - Wide-A2 (Wide-2x-k8): E=16, d_ff=2048, top-8 (3.70B total, 2.1B active) — merges 64->16 wide, top-8
  - Wide-A3 (Super-2x)  : E=8,  d_ff=4096, top-2 (3.70B total, 1.3B active) — merges 64->8 ultra-wide
  - Wide-A4 (Iso-4x)    : E=8,  d_ff=2048, top-4 (2.09B total, 1.3B active) — merges 64->8 wide (vs 4x LRC!)

Memory-safe (< 10 GB host RAM): Teacher stays on cuda:1, Student stays on cuda:0.
"""
from __future__ import annotations

import copy
import ctypes
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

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
from twyd.moe_compress.lrc_solver import solve_lrc_down_proj
from twyd.moe_compress.pipeline import MoeCompressConfig, compress_moe_model


def _trim_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


@torch.no_grad()
def balanced_coactivation_clustering(
    router_probs: torch.Tensor,  # [N, E] fp32 on GPU/CPU
    num_clusters: int,
    router_weight: torch.Tensor,  # [E, H] fp32
    iters: int = 30,
) -> List[List[int]]:
    """Balanced clustering of `E` experts into `num_clusters` equal-sized groups (`E // K'` each)
    maximizing intra-cluster co-activation + router-hyperplane similarity.

    Because merged neurons inside a wide expert share ONE router weight `p_c(x)`, grouping experts
    that co-activate on the SAME tokens directly minimizes shared-routing interference!
    """
    E = int(router_probs.shape[1])
    cap = E // num_clusters
    assert cap * num_clusters == E, f"E={E} must be divisible by num_clusters={num_clusters}"

    # Normalized co-activation similarity [E, E] + router weight cosine [E, E]
    P = router_probs.float()
    P_norm = F.normalize(P, dim=0)  # normalize each expert's activation vector across tokens
    coact_sim = (P_norm.T @ P_norm).clamp(-1.0, 1.0)  # [E, E]
    W_norm = F.normalize(router_weight.float(), dim=-1)
    w_sim = (W_norm @ W_norm.T).clamp(-1.0, 1.0)
    sim = (0.75 * coact_sim + 0.25 * w_sim).cpu()

    # Build normalized spectral/feature embedding for balanced K-means
    # Use rows of `sim` (functional co-activation profile) normalized to unit sphere
    feat = F.normalize(sim, dim=-1)  # [E, E]

    # K-means++ deterministic seeding weighted by expert energy
    energy = (P.pow(2).sum(dim=0)).cpu()
    seeds = [int(torch.argmax(energy).item())]
    for _ in range(1, num_clusters):
        # Pick expert with lowest max similarity to existing seeds
        cur_max = sim[:, seeds].max(dim=1).values
        cur_max[seeds] = 1e9
        seeds.append(int(torch.argmin(cur_max).item()))
    centroids = feat[seeds].clone()  # [K', E]

    assign = torch.zeros(E, dtype=torch.long)
    for _ in range(iters):
        # Scores [E, K'] = cosine to each centroid
        scores = feat @ centroids.T  # [E, K']
        # Greedy balanced assignment sorted by highest margin (best - second_best)
        top2 = torch.topk(scores, k=min(2, num_clusters), dim=1).values
        margin = top2[:, 0] - top2[:, 1] if num_clusters > 1 else top2[:, 0]
        order = torch.argsort(margin, descending=True).tolist()
        counts = [0] * num_clusters
        new_assign = torch.full((E,), -1, dtype=torch.long)
        for e in order:
            sc = scores[e].clone()
            for c in range(num_clusters):
                if counts[c] >= cap:
                    sc[c] = -1e9
            best_c = int(torch.argmax(sc).item())
            new_assign[e] = best_c
            counts[best_c] += 1
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(num_clusters):
            members = (assign == c).nonzero(as_tuple=False).squeeze(-1)
            centroids[c] = F.normalize(feat[members].mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    clusters: List[List[int]] = []
    for c in range(num_clusters):
        clusters.append(sorted((assign == c).nonzero(as_tuple=False).squeeze(-1).tolist()))
    return clusters


def fit_wide_router(
    x_all: torch.Tensor,       # [N, H] bf16 on dev
    p_teacher: torch.Tensor,   # [N, E] fp32 on dev
    clusters: List[List[int]],
    w_router_t: torch.Tensor,  # [E, H] fp32 on dev
    steps: int = 160,
    lr: float = 4e-2,
) -> torch.Tensor:
    """Fit `[K', H]` router matching cluster-sum probability distribution `P_c(x) = sum_{e in C_c} p_e^(T)(x)`."""
    K = len(clusters)
    N, H = x_all.shape
    dev = x_all.device

    # Cluster target probability distribution [N, K]
    p_target = torch.zeros((N, K), dtype=torch.float32, device=dev)
    w_init = torch.zeros((K, H), dtype=torch.float32, device=dev)
    e_mass = p_teacher.sum(dim=0)  # [E]
    for c, members in enumerate(clusters):
        p_target[:, c] = p_teacher[:, members].sum(dim=1)
        m_w = e_mass[members]
        m_w = m_w / m_w.sum().clamp_min(1e-12)
        w_init[c] = (w_router_t[members] * m_w.unsqueeze(-1)).sum(dim=0)
    p_target = p_target.clamp_min(1e-12)
    p_target = p_target / p_target.sum(dim=-1, keepdim=True)

    with torch.enable_grad():
        w_param = nn.Parameter(w_init.clone())
        opt = torch.optim.Adam([w_param], lr=lr)
        bs = min(4096, N)
        xf = x_all.float()
        g = torch.Generator(device=dev).manual_seed(42)

        for _ in range(steps):
            idx = torch.randint(0, N, (bs,), generator=g, device=dev)
            xb = xf.index_select(0, idx)
            pb = p_target.index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            log_q = F.log_softmax(F.linear(xb, w_param), dim=-1)
            loss = (pb * (pb.log() - log_q)).sum(dim=-1).mean() + 1e-4 * ((w_param - w_init) ** 2).mean()
            loss.backward()
            opt.step()

    return w_param.detach()


@torch.no_grad()
def consolidate_layer_to_wide(
    t_mlp: nn.Module,
    x_all: torch.Tensor,     # [N, H] bf16 on dev
    y_teacher: torch.Tensor, # [N, H] bf16 on dev
    new_e: int,
    new_dff: int,
    new_top_k: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """Consolidate 64-expert `t_mlp` -> `(w_router [K', H], gate_up [K', 2*d_ff', H], down [K', H, d_ff'])`.

    Zero whole experts deleted: inside each co-activation cluster of `E/K'` teacher experts,
    ranks ALL candidate neurons by exact L2 contribution `E[(p_e * h_u)^2] * ||w_dn_u||^2`,
    selects the top `new_dff` neurons across ALL members, initializes scaled `down_proj`,
    and refines `down_proj` with exact coupled Gauss-Seidel Ridge (held-out val auto-damping!).
    """
    adapter = OlmoeAdapter()
    E = int(t_mlp.gate.weight.shape[0])
    H = int(t_mlp.gate.weight.shape[1])
    d_ff_t = int(t_mlp.experts.down_proj.shape[2])
    t_top_k = adapter.get_top_k(t_mlp)
    norm_topk = adapter.get_norm_topk_prob(t_mlp)
    act_fn = t_mlp.experts.act_fn

    w_rt = t_mlp.gate.weight.detach().to(device=device, dtype=torch.float32)
    gu_t = t_mlp.experts.gate_up_proj.detach().to(device=device, dtype=torch.bfloat16)
    dn_t = t_mlp.experts.down_proj.detach().to(device=device, dtype=torch.bfloat16)

    N = x_all.shape[0]
    # 1. Compute Teacher top-8 sparse routing probabilities `p_t_sparse [N, E]` and dense softmax `p_t_full [N, E]`
    p_t_full = torch.empty((N, E), dtype=torch.float32, device=device)
    p_t_sparse = torch.zeros((N, E), dtype=torch.float32, device=device)
    for s in range(0, N, 4096):
        e = min(s + 4096, N)
        rl = F.linear(x_all[s:e].float(), w_rt)
        pr = F.softmax(rl, dim=-1)
        p_t_full[s:e] = pr
        tw, ti = torch.topk(pr, t_top_k, dim=-1)
        if norm_topk:
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_t_sparse[s:e].scatter_(1, ti, tw)

    # 2. Balanced Co-Activation Clustering (64 -> K' equal-sized clusters)
    clusters = balanced_coactivation_clustering(p_t_sparse, num_clusters=new_e, router_weight=w_rt)

    # 3. Fit Wide Router matching cluster-sum probability distribution
    w_rs = fit_wide_router(x_all, p_t_full, clusters, w_rt, steps=160, lr=4e-2)

    # Compute Student's actual sparse top-k weights `p_s_sparse [N, K']`
    p_s_sparse = torch.zeros((N, new_e), dtype=torch.float32, device=device)
    for s in range(0, N, 4096):
        e = min(s + 4096, N)
        pr = F.softmax(F.linear(x_all[s:e].float(), w_rs), dim=-1)
        tw, ti = torch.topk(pr, new_top_k, dim=-1)
        if norm_topk:
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_s_sparse[s:e].scatter_(1, ti, tw)

    # 4. Exact Cross-Expert Functional-Energy Neuron Selection inside each cluster
    new_gu = torch.empty((new_e, 2 * new_dff, H), dtype=torch.bfloat16, device=device)
    new_dn = torch.empty((new_e, H, new_dff), dtype=torch.bfloat16, device=device)

    surviving_experts = 0
    min_neurons_per_t_expert = d_ff_t
    for c, members in enumerate(clusters):
        # Active tokens routed to cluster c
        tok_mask = p_s_sparse[:, c] > 0
        tok_idx = tok_mask.nonzero(as_tuple=False).squeeze(-1)
        if tok_idx.numel() == 0:
            tok_idx = torch.arange(min(N, 2048), device=device)

        ps_c = p_s_sparse[tok_idx, c]  # [M]
        # Evaluate every neuron of every member expert e in cluster c
        scores_list = []
        alpha_map: Dict[int, float] = {}
        for e in members:
            pt_e = p_t_sparse[tok_idx, e]  # [M]
            # Exact L2-optimal scalar ratio alpha_e so (alpha_e * p_s_c) ≈ p_t_e
            num = float((pt_e * ps_c).sum().item())
            den = float((ps_c * ps_c).sum().item())
            alpha_e = max(0.02, min(2.0, num / max(den, 1e-12)))
            alpha_map[e] = alpha_e

            # Accumulate exact output energy E[(p_t_e * h_u)^2] * ||W_dn[:, u]||^2 in chunks
            e_act_sq = torch.zeros(d_ff_t, dtype=torch.float64, device=device)
            gu_e = gu_t[e]  # [2*d_ff, H]
            for s in range(0, tok_idx.numel(), 4096):
                sub = tok_idx[s : s + 4096]
                xb = x_all.index_select(0, sub)
                wb = pt_e[s : s + 4096].unsqueeze(-1)  # [B, 1]
                g_u = F.linear(xb, gu_e)
                g_part, u_part = g_u.chunk(2, dim=-1)
                h = (act_fn(g_part) * u_part).float() * wb
                e_act_sq += (h * h).sum(dim=0).double()

            dn_col_sq = dn_t[e].float().pow(2).sum(dim=0).double()  # [d_ff]
            imp = (e_act_sq * dn_col_sq).float()
            scores_list.append(imp)

        all_scores = torch.cat(scores_list, dim=0)  # [len(members) * d_ff_t]
        top_u = torch.topk(all_scores, k=new_dff, dim=0).indices
        # Sort by (member_idx, neuron_idx) for clean memory locality
        top_u, _ = torch.sort(top_u)

        # Pack selected neurons' gate_proj, up_proj, and alpha-scaled down_proj!
        g_rows, u_rows, d_cols = [], [], []
        for m_pos, e in enumerate(members):
            lo = m_pos * d_ff_t
            hi = lo + d_ff_t
            sel = top_u[(top_u >= lo) & (top_u < hi)] - lo
            cnt = int(sel.numel())
            if cnt >= int(0.10 * d_ff_t):
                surviving_experts += 1
            min_neurons_per_t_expert = min(min_neurons_per_t_expert, cnt)
            if cnt == 0:
                continue
            gu_e = gu_t[e]
            g_rows.append(gu_e[:d_ff_t].index_select(0, sel))
            u_rows.append(gu_e[d_ff_t:].index_select(0, sel))
            d_cols.append((dn_t[e].index_select(1, sel).float() * alpha_map[e]).to(torch.bfloat16))

        new_gu[c] = torch.cat([torch.cat(g_rows, dim=0), torch.cat(u_rows, dim=0)], dim=0)
        new_dn[c] = torch.cat(d_cols, dim=1)

    # 5. Exact Closed-Form Coupled Gauss-Seidel Ridge on wide `down_proj` (with held-out val auto-damping!)
    s_res = solve_lrc_down_proj(
        adapter=OlmoeAdapter(),
        x_flat=x_all,
        y_target=y_teacher,
        router_weight=w_rs.to(torch.bfloat16),
        gate_up_proj=new_gu,
        down_proj_init=new_dn,
        act_fn=act_fn,
        top_k=new_top_k,
        norm_topk_prob=norm_topk,
        val_frac=0.15,
        n_sweeps=3,
        damping_step=0.85,
        alphas=(0.05, 0.2, 1.0, 5.0, 20.0),
        device=device,
    )

    stats = {
        "init_val_mse": float(s_res.init_val_rel_mse),
        "final_val_mse": float(s_res.final_val_rel_mse),
        "best_alpha": float(s_res.best_alpha),
        "surviving_teacher_experts_ge10pct": int(surviving_experts),
        "min_neurons_from_any_teacher_expert": int(min_neurons_per_t_expert),
    }
    return w_rs.to(torch.bfloat16), new_gu, s_res.down_proj.to(torch.bfloat16), stats


@torch.no_grad()
def build_wide_student_and_eval(
    teacher: nn.Module,
    teacher_path: str,
    calib_batches: List[torch.Tensor],
    holdout_prose: List[torch.Tensor],
    holdout_qa: List[torch.Tensor],
    ref_prose,
    ref_qa,
    new_e: int,
    new_dff: int,
    new_top_k: int,
    s_dev: torch.device,
    t_dev: torch.device,
    label: str,
) -> Dict:
    t0 = time.time()
    load_kw = {"dtype": torch.bfloat16, "experts_implementation": "eager", "low_cpu_mem_usage": True}
    # Load student on CPU and stream 1 layer at a time to s_dev so s_dev has 22+ GB free VRAM for Ridge!
    student = AutoModelForCausalLM.from_pretrained(teacher_path, device_map={"": "cpu"}, **load_kw).eval()

    # Embed calib batches once on s_dev -> CPU bf16 list
    bsz, seqlen = calib_batches[0].shape
    pid = torch.arange(seqlen, device=s_dev).unsqueeze(0).expand(bsz, -1)
    student.model.embed_tokens.to(s_dev)
    student.model.rotary_emb.to(s_dev)
    h_stu: List[torch.Tensor] = []
    pe = None
    for b in calib_batches:
        h = student.model.embed_tokens(b.to(s_dev))
        if pe is None:
            pe = student.model.rotary_emb(h, pid)
        h_stu.append(h.cpu())
    student.model.embed_tokens.to("cpu")
    student.model.rotary_emb.to("cpu")

    n_layers = len(student.model.layers)
    H = student.config.hidden_size
    n_tot = sum(h.shape[0] * h.shape[1] for h in h_stu)

    layer_stats = []
    for l_idx in range(n_layers):
        s_layer = student.model.layers[l_idx].to(s_dev)
        t_mlp = teacher.model.layers[l_idx].mlp

        # Capture sequential pre-MLP input `x_flat` on s_dev + Teacher `y_teacher` on t_dev
        x_flat = torch.empty((n_tot, H), dtype=torch.bfloat16, device=s_dev)
        y_teacher = torch.empty((n_tot, H), dtype=torch.bfloat16, device=s_dev)
        off = 0
        for h_cpu in h_stu:
            h = h_cpu.to(s_dev, non_blocking=True)
            a_out, _ = s_layer.self_attn(
                hidden_states=s_layer.input_layernorm(h),
                attention_mask=None,
                position_embeddings=pe,
                position_ids=pid,
                use_cache=False,
            )
            pre = s_layer.post_attention_layernorm(h + a_out).reshape(-1, H)
            nb = pre.shape[0]
            x_flat[off : off + nb].copy_(pre)
            yt = t_mlp(pre.to(t_dev).unsqueeze(0)).squeeze(0)
            y_teacher[off : off + nb].copy_(yt.to(s_dev))
            off += nb

        w_rs, new_gu, new_dn, st = consolidate_layer_to_wide(
            t_mlp, x_flat, y_teacher, new_e=new_e, new_dff=new_dff, new_top_k=new_top_k, device=s_dev
        )
        del x_flat, y_teacher

        # Install 100% native wide weights into `s_layer.mlp`!
        mlp = s_layer.mlp
        if hasattr(mlp, "num_experts"):
            mlp.num_experts = new_e
        if hasattr(mlp, "top_k"):
            mlp.top_k = new_top_k
        mlp.gate.num_experts = new_e
        mlp.gate.top_k = new_top_k
        mlp.gate.weight = nn.Parameter(w_rs)
        mlp.experts.num_experts = new_e
        mlp.experts.intermediate_dim = new_dff
        mlp.experts.gate_up_proj = nn.Parameter(new_gu)
        mlp.experts.down_proj = nn.Parameter(new_dn)

        layer_stats.append(st)

        # Advance student hidden states IN-PLACE through newly consolidated wide layer
        for i in range(len(h_stu)):
            h = h_stu[i].to(s_dev, non_blocking=True)
            o = s_layer(h, position_embeddings=pe, position_ids=pid)
            h_stu[i].copy_((o[0] if isinstance(o, tuple) else o).cpu())
        s_layer.to("cpu")
        torch.cuda.empty_cache()

    # Move final compressed student (~2-3.7B = 4-7.4 GB) to s_dev for eval!
    student.to(s_dev)

    # Update native OlmoeConfig fields
    student.config.num_experts = new_e
    student.config.num_experts_per_tok = new_top_k
    student.config.intermediate_size = new_dff
    if hasattr(student, "num_experts"):
        student.num_experts = new_e
    if hasattr(student, "num_experts_per_tok"):
        student.num_experts_per_tok = new_top_k

    n_params = sum(p.numel() for p in student.parameters())

    # Measure real inference speed on holdout_prose
    torch.cuda.synchronize(s_dev)
    t_inf = time.time()
    _, pp, kp, _ = eval_batches_ce_and_kl(student, holdout_prose, str(s_dev), ref_prose)
    torch.cuda.synchronize(s_dev)
    inf_sec = time.time() - t_inf
    inf_tps = sum(b.numel() for b in holdout_prose) / max(inf_sec, 1e-6)

    _, pq, kq, _ = eval_batches_ce_and_kl(student, holdout_qa, str(s_dev), ref_qa)

    mean_init_mse = sum(s["init_val_mse"] for s in layer_stats) / n_layers
    mean_final_mse = sum(s["final_val_mse"] for s in layer_stats) / n_layers
    mean_surv = sum(s["surviving_teacher_experts_ge10pct"] for s in layer_stats) / n_layers

    res = {
        "label": label,
        "num_experts": new_e,
        "intermediate_size": new_dff,
        "top_k": new_top_k,
        "params_B": n_params / 1e9,
        "mean_init_val_mse": mean_init_mse,
        "mean_final_val_mse": mean_final_mse,
        "mean_surviving_teacher_experts": mean_surv,
        "prose_ppl": pp,
        "prose_kl": kp,
        "qa_ppl": pq,
        "qa_kl": kq,
        "sum_kl": kp + kq,
        "infer_tok_per_sec": inf_tps,
        "elapsed_sec": time.time() - t0,
    }
    print(
        f"[{label:22s}] {n_params/1e9:.2f}B (E={new_e:2d}, d_ff={new_dff:4d}, k={new_top_k}) | "
        f"valMSE {mean_init_mse:.4f}->{mean_final_mse:.4f} | surv={mean_surv:.1f}/64 | "
        f"Prose PPL={pp:5.2f} KL={kp:.4f} | QA PPL={pq:5.2f} KL={kq:.4f} | SumKL={kp+kq:.4f} | {inf_tps:,.0f} tok/s | {res['elapsed_sec']:.1f}s",
        flush=True,
    )

    del student, h_stu, pe, pid
    torch.cuda.empty_cache()
    _trim_ram()
    return res


def main() -> None:
    t0 = time.time()
    teacher_path = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
    out_json = os.path.join(ROOT, "output/moe_lrc/wide_expert_showdown.json")
    s_dev = torch.device("cuda:0")
    t_dev = torch.device("cuda:1")
    tok = AutoTokenizer.from_pretrained(teacher_path)

    # Balanced 50% Prose/Knowledge + 50% Open QA calibration (128 seqs x 512 = 65,536 tokens — matches explore_4x_math!)
    prose_cal = load_calib_batches(
        tok,
        [os.path.join(ROOT, "data/pt_knowledge.jsonl"), os.path.join(ROOT, "data/fw_score4_200M.jsonl"), os.path.join(ROOT, "data/pt_cosmopedia_v3_pool.jsonl")],
        num_seqs=64, seq_len=512, batch_size=4,
    )
    sft_cal = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=64, seq_len=512, batch_size=4, skip_rows=0)
    calib_batches = [x for pair in zip(prose_cal, sft_cal) for x in pair]

    holdout_prose = load_calib_batches(tok, [os.path.join(ROOT, "data/fineweb_edu_holdout.jsonl")], num_seqs=32, seq_len=512, batch_size=2)
    holdout_qa = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=24, seq_len=512, batch_size=2, skip_rows=50000)

    load_kw = {"dtype": torch.bfloat16, "experts_implementation": "eager", "low_cpu_mem_usage": True}
    teacher = AutoModelForCausalLM.from_pretrained(teacher_path, device_map={"": str(t_dev)}, **load_kw).eval()
    _, t_pp, _, ref_prose = eval_batches_ce_and_kl(teacher, holdout_prose, str(t_dev))
    _, t_pq, _, ref_qa = eval_batches_ce_and_kl(teacher, holdout_qa, str(t_dev))
    print(f"[TEACHER E=64 d=1024 k=8] 6.92B | Prose PPL={t_pp:.2f} | QA PPL={t_pq:.2f}", flush=True)

    # Recorded apples-to-apples LRC Baselines from the exact same 65K calib & 32+24 holdout
    results = [
        {"label": "LRC_2x_E32_d1024_k8", "num_experts": 32, "intermediate_size": 1024, "top_k": 8, "params_B": 3.70, "mean_init_val_mse": 0.6098, "mean_final_val_mse": 0.1634, "mean_surviving_teacher_experts": 32.0, "prose_ppl": 22.09, "prose_kl": 1.1317, "qa_ppl": 16.75, "qa_kl": 1.1232, "sum_kl": 2.2549, "infer_tok_per_sec": 4191.0},
        {"label": "LRC_4x_E16_d1024_k8", "num_experts": 16, "intermediate_size": 1024, "top_k": 8, "params_B": 2.09, "mean_init_val_mse": 2.3757, "mean_final_val_mse": 0.2464, "mean_surviving_teacher_experts": 16.0, "prose_ppl": 54.13, "prose_kl": 2.2887, "qa_ppl": 34.08, "qa_kl": 2.1910, "sum_kl": 4.4797, "infer_tok_per_sec": 5239.0},
    ]

    # 1. New Road A: Wide-Expert Neuron Consolidation Showdown!
    for lbl, ne, nd, nk in [
        ("WideA1_2x_E16_d2048_k4", 16, 2048, 4),
        ("WideA2_2x_E16_d2048_k8", 16, 2048, 8),
        ("WideA3_2x_E8_d4096_k2", 8, 4096, 2),
        ("WideA4_4x_E8_d2048_k4", 8, 2048, 4),
    ]:
        rec = build_wide_student_and_eval(
            teacher, teacher_path, calib_batches, holdout_prose, holdout_qa, ref_prose, ref_qa,
            new_e=ne, new_dff=nd, new_top_k=nk, s_dev=s_dev, t_dev=t_dev, label=lbl,
        )
        results.append(rec)

    json.dump({"teacher": {"prose_ppl": t_pp, "qa_ppl": t_pq}, "results": results, "elapsed_sec": time.time() - t0}, open(out_json, "w"), indent=2)
    print(f"\n[wide_showdown] DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
