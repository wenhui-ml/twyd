#!/usr/bin/env python3
"""Mechanistic Forensics on 4x BlockDistill (`olmoe-blockdistill-e16-k8`) vs Teacher-E64.

Measures:
  1. Per-layer local MoE error, norm shrinkage, attention drift amplification,
     and true residual trajectory drift H_{l+1}^(S) vs H_{l+1}^(T) across L00..L15.
  2. Exact causal Layer Swap-Test:
     - Single-layer damage: Teacher with ONLY layer l replaced by Student MLP -> SumKL.
       Computes the exact Super-Additivity Ratio R = KL_total / sum_l KL(T -> S[l]).
     - Single-layer oracle rescue: Student with ONLY layer l restored to Teacher MLP.
  3. Post-hoc native calibration diagnostics:
     - Optimal global logit temperature tau* (absorbable into model.norm.weight!).
     - Per-channel diagonal rescale of `model.norm.weight` (2048 params, 100% native).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.compress_moe_lrc import load_calib_batches
from scripts.explore_4x_math import eval_batches_ce_and_kl, load_sft_calib_batches


@torch.no_grad()
def collect_trajectory(model, batches: List[torch.Tensor], device: torch.device):
    """Run model layer-by-layer on GPU, returning per-layer hidden states, attn deltas, and moe deltas on CPU fp32."""
    n_layers = len(model.model.layers)
    # Concatenate batches along batch dim? Keep as list to save memory
    # Returns per layer l: list of tensors over batches
    h_in_list = []
    attn_out_list = [[] for _ in range(n_layers)]
    pre_mlp_list = [[] for _ in range(n_layers)]
    moe_out_list = [[] for _ in range(n_layers)]
    h_out_list = [[] for _ in range(n_layers)]

    for batch in batches:
        ids = batch.to(device)
        h = model.model.embed_tokens(ids)
        bsz, seqlen = ids.shape
        pos_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = model.model.rotary_emb(h, pos_ids)

        for l_idx, layer in enumerate(model.model.layers):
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
            moe_out = layer.mlp(pre_mlp)
            h = h_mid + moe_out

            attn_out_list[l_idx].append(attn_out.detach().float().cpu())
            pre_mlp_list[l_idx].append(pre_mlp.detach().float().cpu())
            moe_out_list[l_idx].append(moe_out.detach().float().cpu())
            h_out_list[l_idx].append(h.detach().float().cpu())

    return attn_out_list, pre_mlp_list, moe_out_list, h_out_list


@torch.no_grad()
def eval_ce_kl_with_temp(model, batches, device: str, ref_logits_list, temp: float = 1.0):
    dev = torch.device(device)
    tot_nll = 0.0
    tot_kl = 0.0
    tot_tok = 0
    for idx, batch in enumerate(batches):
        ids = batch.to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float() / temp
        targets = ids[:, 1:]
        n_tok = targets.numel()
        tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
        ref_l = ref_logits_list[idx].to(dev).float()
        log_p_t = F.log_softmax(ref_l, dim=-1)
        p_t = log_p_t.exp()
        log_p_s = F.log_softmax(logits, dim=-1)
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).sum().item()
        tot_kl += float(kl)
        tot_tok += n_tok
    ce = tot_nll / max(tot_tok, 1)
    return ce, math.exp(min(ce, 20.0)), tot_kl / max(tot_tok, 1)


def main() -> None:
    t0 = time.time()
    teacher_path = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
    student_path = os.path.join(ROOT, "output/moe_lrc/olmoe-blockdistill-e16-k8")
    out_json = os.path.join(ROOT, "output/moe_lrc/diagnose_blockdistill_4x.json")

    dev_t = torch.device("cuda:0")
    dev_s = torch.device("cuda:1")
    tok = AutoTokenizer.from_pretrained(teacher_path)

    # Disjoint holdouts (identical to explore_4x_math / distill_moe_blocks)
    holdout_prose = load_calib_batches(tok, [os.path.join(ROOT, "data/fineweb_edu_holdout.jsonl")], num_seqs=32, seq_len=512, batch_size=2)
    holdout_qa = load_sft_calib_batches(tok, os.path.join(ROOT, "data/sft_paper8.jsonl"), num_seqs=24, seq_len=512, batch_size=2, skip_rows=50000)

    # Smaller subset for trajectory stats (8 prose + 8 QA seqs = 8192 tokens)
    traj_batches = holdout_prose[:4] + holdout_qa[:4]

    load_kw = {"dtype": torch.bfloat16, "experts_implementation": "eager", "low_cpu_mem_usage": True}
    print("[diag] loading Teacher on cuda:0 and Student on cuda:1 ...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_path, device_map={"": "cuda:0"}, **load_kw).eval()
    student = AutoModelForCausalLM.from_pretrained(student_path, device_map={"": "cuda:1"}, **load_kw).eval()

    # Baseline Teacher + Student eval
    _, t_ppl_p, _, ref_prose = eval_batches_ce_and_kl(teacher, holdout_prose, "cuda:0")
    _, t_ppl_q, _, ref_qa = eval_batches_ce_and_kl(teacher, holdout_qa, "cuda:0")
    _, s_ppl_p, s_kl_p, _ = eval_batches_ce_and_kl(student, holdout_prose, "cuda:1", ref_prose)
    _, s_ppl_q, s_kl_q, _ = eval_batches_ce_and_kl(student, holdout_qa, "cuda:1", ref_qa)
    s_sum_kl = s_kl_p + s_kl_q
    print(f"[TEACHER] Prose PPL={t_ppl_p:.2f} | QA PPL={t_ppl_q:.2f}", flush=True)
    print(f"[STUDENT] Prose PPL={s_ppl_p:.2f} KL={s_kl_p:.4f} | QA PPL={s_ppl_q:.2f} KL={s_kl_q:.4f} | SumKL={s_sum_kl:.4f}", flush=True)

    # 1. Trajectory Drift & Norm Shrinkage Analysis
    print("\n=== 1. PER-LAYER TRAJECTORY DRIFT & NORM SHRINKAGE ===", flush=True)
    t_attn, t_pre, t_moe, t_h = collect_trajectory(teacher, traj_batches, dev_t)
    s_attn, s_pre, s_moe, s_h = collect_trajectory(student, traj_batches, dev_s)

    n_layers = len(teacher.model.layers)
    traj_stats = []
    for l_idx in range(n_layers):
        # Compute local teacher MoE(X_s) on Student's pre-MLP input!
        t_mlp = teacher.model.layers[l_idx].mlp
        local_sq_err = 0.0
        local_sq_ref = 0.0
        local_norm_s = 0.0
        local_norm_t = 0.0
        with torch.no_grad():
            for xs, ys in zip(s_pre[l_idx], s_moe[l_idx]):
                yt_on_xs = t_mlp(xs.to(dev_t, dtype=torch.bfloat16)).float().cpu()
                local_sq_err += float(((ys - yt_on_xs) ** 2).sum().item())
                local_sq_ref += float((yt_on_xs ** 2).sum().item())
                local_norm_s += float((ys ** 2).sum().item())
                local_norm_t += float((yt_on_xs ** 2).sum().item())
        local_rel_mse = local_sq_err / max(local_sq_ref, 1e-12)
        moe_norm_ratio = math.sqrt(local_norm_s / max(local_norm_t, 1e-12))

        # True trajectory drift H_{l+1}^(S) vs H_{l+1}^(T)
        hs = torch.cat([x.reshape(-1, x.size(-1)) for x in s_h[l_idx]], dim=0)
        ht = torch.cat([x.reshape(-1, x.size(-1)) for x in t_h[l_idx]], dim=0)
        traj_rel_mse = float(((hs - ht) ** 2).sum().item() / max(float((ht ** 2).sum().item()), 1e-12))
        traj_cos = float(F.cosine_similarity(hs, ht, dim=-1).mean().item())
        h_norm_ratio = float(hs.norm().item() / max(ht.norm().item(), 1e-12))

        # Attention drift amplification
        as_ = torch.cat([x.reshape(-1, x.size(-1)) for x in s_attn[l_idx]], dim=0)
        at_ = torch.cat([x.reshape(-1, x.size(-1)) for x in t_attn[l_idx]], dim=0)
        attn_rel_mse = float(((as_ - at_) ** 2).sum().item() / max(float((at_ ** 2).sum().item()), 1e-12))

        # True MoE output vs Teacher MoE(X_t)
        ms = torch.cat([x.reshape(-1, x.size(-1)) for x in s_moe[l_idx]], dim=0)
        mt = torch.cat([x.reshape(-1, x.size(-1)) for x in t_moe[l_idx]], dim=0)
        moe_traj_mse = float(((ms - mt) ** 2).sum().item() / max(float((mt ** 2).sum().item()), 1e-12))

        row = {
            "layer": l_idx,
            "local_moe_rel_mse": local_rel_mse,
            "moe_norm_ratio": moe_norm_ratio,
            "attn_drift_mse": attn_rel_mse,
            "moe_traj_mse": moe_traj_mse,
            "H_traj_rel_mse": traj_rel_mse,
            "H_traj_cos": traj_cos,
            "H_norm_ratio": h_norm_ratio,
        }
        traj_stats.append(row)
        print(
            f"L{l_idx:02d} | localMoE_MSE={local_rel_mse:.4f} (||S||/||T||={moe_norm_ratio:.3f}) | "
            f"AttnDrift={attn_rel_mse:.4f} | H_traj_MSE={traj_rel_mse:.4f} cos={traj_cos:.4f} (||Hs||/||Ht||={h_norm_ratio:.3f})",
            flush=True,
        )

    del t_attn, t_pre, t_moe, t_h, s_attn, s_pre, s_moe, s_h

    # 2. Exact Causal Layer Swap-Test (use 16 prose + 12 QA seqs for speed — still 14k tokens!)
    swap_prose = holdout_prose[:8]
    swap_qa = holdout_qa[:6]
    ref_p_sub = ref_prose[:8]
    ref_q_sub = ref_qa[:6]

    _, _, s_kl_p_sub, _ = eval_batches_ce_and_kl(student, swap_prose, "cuda:1", ref_p_sub)
    _, _, s_kl_q_sub, _ = eval_batches_ce_and_kl(student, swap_qa, "cuda:1", ref_q_sub)
    s_sub_sum = s_kl_p_sub + s_kl_q_sub

    print(f"\n=== 2. CAUSAL LAYER SWAP-TEST (Student sub SumKL={s_sub_sum:.4f}) ===", flush=True)
    swap_stats = []
    sum_single_damage_p = 0.0
    sum_single_damage_q = 0.0
    for l_idx in range(n_layers):
        t_mlp_orig = teacher.model.layers[l_idx].mlp
        s_mlp_orig = student.model.layers[l_idx].mlp

        # A) Single-layer damage: Teacher with ONLY layer l = Student MLP
        s_mlp_on_t = s_mlp_orig.to(dev_t)
        teacher.model.layers[l_idx].mlp = s_mlp_on_t
        _, dmg_ppl_p, dmg_kl_p, _ = eval_batches_ce_and_kl(teacher, swap_prose, "cuda:0", ref_p_sub)
        _, dmg_ppl_q, dmg_kl_q, _ = eval_batches_ce_and_kl(teacher, swap_qa, "cuda:0", ref_q_sub)
        teacher.model.layers[l_idx].mlp = t_mlp_orig
        s_mlp_orig.to(dev_s)

        # B) Single-layer oracle rescue: Student with ONLY layer l = Teacher MLP
        t_mlp_on_s = t_mlp_orig.to(dev_s)
        student.model.layers[l_idx].mlp = t_mlp_on_s
        _, rsc_ppl_p, rsc_kl_p, _ = eval_batches_ce_and_kl(student, swap_prose, "cuda:1", ref_p_sub)
        _, rsc_ppl_q, rsc_kl_q, _ = eval_batches_ce_and_kl(student, swap_qa, "cuda:1", ref_q_sub)
        student.model.layers[l_idx].mlp = s_mlp_orig
        t_mlp_orig.to(dev_t)

        dmg_sum = dmg_kl_p + dmg_kl_q
        rsc_sum = rsc_kl_p + rsc_kl_q
        rsc_gain = s_sub_sum - rsc_sum
        sum_single_damage_p += dmg_kl_p
        sum_single_damage_q += dmg_kl_q

        swap_stats.append({
            "layer": l_idx,
            "T_to_S_prose_kl": dmg_kl_p,
            "T_to_S_qa_kl": dmg_kl_q,
            "T_to_S_sum_kl": dmg_sum,
            "S_to_T_prose_kl": rsc_kl_p,
            "S_to_T_qa_kl": rsc_kl_q,
            "S_to_T_sum_kl": rsc_sum,
            "S_to_T_gain": rsc_gain,
        })
        print(
            f"L{l_idx:02d} | Single-Layer Damage (T->S[l]): ProseKL={dmg_kl_p:.4f} QAKL={dmg_kl_q:.4f} Sum={dmg_sum:.4f} | "
            f"Oracle Rescue (S->T[l]): Sum={rsc_sum:.4f} (gain={rsc_gain:+.4f})",
            flush=True,
        )

    sum_single_dmg = sum_single_damage_p + sum_single_damage_q
    super_add_ratio = s_sub_sum / max(sum_single_dmg, 1e-12)
    print(
        f"\n[SUPER-ADDITIVITY] Sum of 16 single-layer damages = {sum_single_dmg:.4f} "
        f"(Prose={sum_single_damage_p:.4f}, QA={sum_single_damage_q:.4f}) vs Actual 16-layer SumKL = {s_sub_sum:.4f} "
        f"=> Super-Additivity Ratio R = {super_add_ratio:.2f}x",
        flush=True,
    )

    # 3. Temperature Sweep (check if PPL inflation is pure logit-scale over-confidence!)
    print("\n=== 3. LOGIT TEMPERATURE CALIBRATION SWEEP (absorbable into model.norm.weight!) ===", flush=True)
    temp_stats = []
    for temp in [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.35]:
        _, pp, kp = eval_ce_kl_with_temp(student, holdout_prose, "cuda:1", ref_prose, temp=temp)
        _, pq, kq = eval_ce_kl_with_temp(student, holdout_qa, "cuda:1", ref_qa, temp=temp)
        temp_stats.append({"temp": temp, "prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq})
        print(f"  T={temp:.2f} | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f}", flush=True)

    # 4. Also check multi-layer suffix rescue (L12..L15 restored to Teacher) to see how much lies in the last 4 layers!
    print("\n=== 4. SUFFIX / PREFIX ORACLE DIAGNOSTIC ===", flush=True)
    suffix_stats = []
    for name, layers_to_restore in [
        ("restore_L00_L07", list(range(0, 8))),
        ("restore_L08_L15", list(range(8, 16))),
        ("restore_L12_L15", list(range(12, 16))),
        ("restore_L05_L07_L11_L14", [5, 6, 7, 11, 12, 13, 14]),
    ]:
        saved = {}
        for l_idx in layers_to_restore:
            saved[l_idx] = student.model.layers[l_idx].mlp
            student.model.layers[l_idx].mlp = teacher.model.layers[l_idx].mlp.to(dev_s)
        _, pp, kp, _ = eval_batches_ce_and_kl(student, swap_prose, "cuda:1", ref_p_sub)
        _, pq, kq, _ = eval_batches_ce_and_kl(student, swap_qa, "cuda:1", ref_q_sub)
        for l_idx in layers_to_restore:
            student.model.layers[l_idx].mlp = saved[l_idx]
            teacher.model.layers[l_idx].mlp.to(dev_t)
        suffix_stats.append({"name": name, "prose_ppl": pp, "prose_kl": kp, "qa_ppl": pq, "qa_kl": kq, "sum_kl": kp + kq})
        print(f"  {name:24s} | Prose PPL={pp:.2f} KL={kp:.4f} | QA PPL={pq:.2f} KL={kq:.4f} | SumKL={kp+kq:.4f}", flush=True)

    report = {
        "teacher": {"prose_ppl": t_ppl_p, "qa_ppl": t_ppl_q},
        "student": {"prose_ppl": s_ppl_p, "prose_kl": s_kl_p, "qa_ppl": s_ppl_q, "qa_kl": s_kl_q, "sum_kl": s_sum_kl},
        "super_additivity": {
            "sum_single_damage_prose": sum_single_damage_p,
            "sum_single_damage_qa": sum_single_damage_q,
            "sum_single_damage_total": sum_single_dmg,
            "actual_16layer_sum_kl": s_sub_sum,
            "ratio": super_add_ratio,
        },
        "trajectory": traj_stats,
        "swap_test": swap_stats,
        "temp_sweep": temp_stats,
        "group_oracle": suffix_stats,
        "elapsed_sec": time.time() - t0,
    }
    json.dump(report, open(out_json, "w"), indent=2)
    print(f"\n[diag] DONE in {report['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
