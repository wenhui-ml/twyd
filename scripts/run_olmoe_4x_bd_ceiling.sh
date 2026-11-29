#!/usr/bin/env bash
# 4x BlockDistill -> Full-Bus End-to-End Ceiling Sprint (64 -> 16, top-8, 2.09B = 30.1% params)
#
# Starting from `olmoe-blockdistill-e16-k8` (Avg8 0.5450, Beh7 0.5835, 100% native OlmoeForCausalLM):
#   Stage 2a: Balanced Mixed Online KD (62.5% Knowledge+Cosmopedia+FineWeb + 37.5% Instruct/CoT, ~32.8M tok)
#             - router_kl_weight=0.0 (100% unshackled router!)
#             - trainable_scope=all_no_embed (Full Attention + Full LNs + Full Router + r=128 mergeable MoE LoRA)
#             - attn_lr_scale=0.5 (co-rotates residual coordinate frame with 16 experts!)
#             - 1-step async Teacher prefetch + single-argsort LoRA dispatch
#   Stage 2b: Instruct Online KD-SFT Ceiling Boost on `sft_paper8.jsonl` (~13.1M tok, jsd_beta=0.3)
#   Eval    : Parallel dual-GPU PRESET=paper (26,186 items) on BOTH Stage 2a and Stage 2b native models.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=/home/chenwh/miniconda3/envs/twyd/bin/python3.14

TEACHER=${TEACHER:-$HOME/models/OLMoE-1B-7B-0125-Instruct}
STUDENT=${STUDENT:-$ROOT/output/moe_lrc/olmoe-blockdistill-e16-k8}
OUT_2A=${OUT_2A:-$ROOT/output/moe_lrc/olmoe-bd-e16-k8-mix33M}
OUT_2B=${OUT_2B:-$ROOT/output/moe_lrc/olmoe-bd-e16-k8-mix33M-kdsft}

PT_DATA=(
  "$ROOT/data/pt_knowledge.jsonl"
  "$ROOT/data/pt_cosmopedia_v3_manifold_200M.jsonl"
  "$ROOT/data/fw_score4_200M.jsonl"
)
MIX_SFT_DATA=("$ROOT/data/sft_cot_mix.jsonl")
SFT_DATA=("$ROOT/data/sft_paper8.jsonl")

LORA_RANK=${LORA_RANK:-128}
LORA_ALPHA=${LORA_ALPHA:-128}
STEPS_2A=${STEPS_2A:-1000}
SAVE_2A=${SAVE_2A:-500}
STEPS_2B=${STEPS_2B:-400}

mkdir -p "$OUT_2A" "$OUT_2B"

echo "[4x-bd-ceiling] === Stage 2a: Balanced Mixed Full-Bus KD (${STEPS_2A} steps = ~32.8M tok) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$STUDENT" \
  --out "$OUT_2A" \
  --mode mixed \
  --data "${PT_DATA[@]}" \
  --sft-data "${MIX_SFT_DATA[@]}" \
  --sft-ratio 0.375 \
  --teacher-device cuda:1 --student-device cuda:0 \
  --seq-len 1024 --batch-size 4 --grad-accum 8 \
  --max-steps "$STEPS_2A" --warmup-steps 40 --save-steps "$SAVE_2A" --log-steps 20 \
  --lr 2e-4 --attn-lr-scale 0.5 --router-lr-scale 0.5 \
  --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA" \
  --kl-weight 2.0 --ce-weight 1.0 --hidden-align-weight 0.4 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_2A/train.log" 2>&1
echo "[4x-bd-ceiling] Stage 2a finished rc=$? $(date '+%F %H:%M')"

CK_2A="$OUT_2A/checkpoint-${STEPS_2A}"

echo "[4x-bd-ceiling] === Stage 2b: Instruct Online KD-SFT (${STEPS_2B} steps = ~13.1M tok) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$CK_2A" \
  --out "$OUT_2B" \
  --mode sft \
  --data "${SFT_DATA[@]}" \
  --teacher-device cuda:1 --student-device cuda:0 \
  --seq-len 1024 --batch-size 4 --grad-accum 8 \
  --max-steps "$STEPS_2B" --warmup-steps 20 --save-steps "$STEPS_2B" --log-steps 10 \
  --lr 8e-5 --attn-lr-scale 0.5 --router-lr-scale 0.5 \
  --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA" \
  --kl-weight 2.0 --ce-weight 1.0 --jsd-beta 0.3 --hidden-align-weight 0.2 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_2B/train.log" 2>&1
echo "[4x-bd-ceiling] Stage 2b finished rc=$? $(date '+%F %H:%M')"

CK_2B="$OUT_2B/checkpoint-${STEPS_2B}"

echo "[4x-bd-ceiling] === Parallel Dual-GPU PRESET=paper Evals $(date '+%F %H:%M') ==="
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=0 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_2A" "paper_olmoe_bd_e16_k8_mix33M" \
  > "$ROOT/output/ev_olmoe_bd_e16_k8_mix33M.log" 2>&1 &
PID0=$!

HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=1 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_2B" "paper_olmoe_bd_e16_k8_mix33M_kdsft" \
  > "$ROOT/output/ev_olmoe_bd_e16_k8_mix33M_kdsft.log" 2>&1 &
PID1=$!

wait "$PID0"; RC0=$?
wait "$PID1"; RC1=$?
echo "[4x-bd-ceiling] ALL DONE rc0=$RC0 rc1=$RC1 $(date '+%F %H:%M')"
