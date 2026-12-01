#!/usr/bin/env bash
# 2x Flagship Near-Lossless 3-Stage Sprint (64 -> 32 experts, top-8, 3.70B = 53.4% params)
#
# Starting from `olmoe-lrc-v2-e32-rec20M/checkpoint-600` (Avg8 0.6216, MMLU 0.4153, PPL 12.45):
#   Stage 1.5: Sequential Full-Rank Nonlinear BlockDistill (1.05M balanced Knowledge+Prose+QA,
#              `tok_rel` outlier-safe loss, 1800 steps/layer, ~75 min on 1 GPU) -> `olmoe-bd-e32-k8`
#   Stage 2a : Balanced Mixed Full-Bus Online KD (62.5% Knowledge+Cosmopedia+FineWeb +
#              37.5% sft_paper8+sft_cot_mix round-robin, 800 steps = 26.2M tok, router_kl=0,
#              Full Attn + Full LN + Full Router + r=128 mergeable MoE LoRA, 1-step async Teacher)
#   Stage 2b : Instruct Online KD-SFT (350 steps = 11.5M tok on sft_paper8.jsonl, jsd_beta=0.3)
#   Eval     : PRESET=paper (26,186 items) on Stage 1.5, Stage 2a, and Stage 2b native models.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=/home/chenwh/miniconda3/envs/twyd/bin/python3.14

TEACHER=${TEACHER:-$HOME/models/OLMoE-1B-7B-0125-Instruct}
START_CKPT=${START_CKPT:-$ROOT/output/moe_lrc/olmoe-lrc-v2-e32-rec20M/checkpoint-600}
OUT_BD=${OUT_BD:-$ROOT/output/moe_lrc/olmoe-bd-e32-k8}
OUT_2A=${OUT_2A:-$ROOT/output/moe_lrc/olmoe-bd-e32-k8-mix26M}
OUT_2B=${OUT_2B:-$ROOT/output/moe_lrc/olmoe-bd-e32-k8-mix26M-kdsft}

PT_DATA=(
  "$ROOT/data/pt_knowledge.jsonl"
  "$ROOT/data/pt_cosmopedia_v3_manifold_200M.jsonl"
  "$ROOT/data/fw_score4_200M.jsonl"
)
MIX_SFT_DATA=(
  "$ROOT/data/sft_paper8.jsonl"
  "$ROOT/data/sft_cot_mix.jsonl"
)
SFT_DATA=("$ROOT/data/sft_paper8.jsonl")

STEPS_BD=${STEPS_BD:-1800}
STEPS_2A=${STEPS_2A:-800}
SAVE_2A=${SAVE_2A:-400}
STEPS_2B=${STEPS_2B:-350}

mkdir -p "$OUT_BD" "$OUT_2A" "$OUT_2B"

echo "[2x-flagship] === Stage 1.5: Full-Rank Nonlinear BlockDistill (${STEPS_BD} steps/layer) $(date '+%F %H:%M') ==="
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/distill_moe_blocks.py" \
  --teacher "$TEACHER" \
  --student "$START_CKPT" \
  --out "$OUT_BD" \
  --num-seqs 2048 --seq-len 512 --steps-per-layer "$STEPS_BD" --batch-tokens 4096 \
  --lr 1.5e-4 --router-lr-scale 2.0 --cos-weight 0.2 --aux-weight 0.01 \
  --loss-mode tok_rel --device cuda:0 --teacher-device cuda:1 \
  > "$OUT_BD/distill.log" 2>&1
echo "[2x-flagship] Stage 1.5 finished rc=$? $(date '+%F %H:%M')"

echo "[2x-flagship] === Stage 2a: Balanced Mixed Full-Bus KD (${STEPS_2A} steps = ~26.2M tok) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$OUT_BD" \
  --out "$OUT_2A" \
  --mode mixed \
  --data "${PT_DATA[@]}" \
  --sft-data "${MIX_SFT_DATA[@]}" \
  --sft-ratio 0.375 \
  --teacher-device cuda:1 --student-device cuda:0 \
  --seq-len 1024 --batch-size 4 --grad-accum 8 \
  --max-steps "$STEPS_2A" --warmup-steps 40 --save-steps "$SAVE_2A" --log-steps 20 \
  --lr 1.5e-4 --attn-lr-scale 0.5 --router-lr-scale 0.5 \
  --lora-rank 128 --lora-alpha 128 \
  --kl-weight 2.0 --ce-weight 1.0 --hidden-align-weight 0.4 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_2A/train.log" 2>&1
echo "[2x-flagship] Stage 2a finished rc=$? $(date '+%F %H:%M')"

CK_2A="$OUT_2A/checkpoint-${STEPS_2A}"

echo "[2x-flagship] === Stage 2b: Instruct Online KD-SFT (${STEPS_2B} steps = ~11.5M tok) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$CK_2A" \
  --out "$OUT_2B" \
  --mode sft \
  --data "${SFT_DATA[@]}" \
  --teacher-device cuda:1 --student-device cuda:0 \
  --seq-len 1024 --batch-size 4 --grad-accum 8 \
  --max-steps "$STEPS_2B" --warmup-steps 20 --save-steps "$STEPS_2B" --log-steps 10 \
  --lr 6e-5 --attn-lr-scale 0.5 --router-lr-scale 0.5 \
  --lora-rank 128 --lora-alpha 128 \
  --kl-weight 2.0 --ce-weight 1.0 --jsd-beta 0.3 --hidden-align-weight 0.2 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_2B/train.log" 2>&1
echo "[2x-flagship] Stage 2b finished rc=$? $(date '+%F %H:%M')"

CK_2B="$OUT_2B/checkpoint-${STEPS_2B}"

echo "[2x-flagship] === Parallel Dual-GPU PRESET=paper Evals (Stage 1.5 + Stage 2b, then Stage 2a) $(date '+%F %H:%M') ==="
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=0 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$OUT_BD" "paper_olmoe_bd_e32_k8" \
  > "$ROOT/output/ev_olmoe_bd_e32_k8.log" 2>&1 &
PID0=$!

HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=1 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_2B" "paper_olmoe_bd_e32_k8_mix26M_kdsft" \
  > "$ROOT/output/ev_olmoe_bd_e32_k8_mix26M_kdsft.log" 2>&1 &
PID1=$!

wait "$PID0"; RC0=$?
wait "$PID1"; RC1=$?

HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=0 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_2A" "paper_olmoe_bd_e32_k8_mix26M" \
  > "$ROOT/output/ev_olmoe_bd_e32_k8_mix26M.log" 2>&1
RC2=$?

echo "[2x-flagship] ALL DONE rc0=$RC0 rc1=$RC1 rc2=$RC2 $(date '+%F %H:%M')"
