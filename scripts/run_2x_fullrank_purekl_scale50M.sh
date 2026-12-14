#!/usr/bin/env bash
# New Road B Scale-Up: 2x (E=32, d_ff=1024, k=8, 3.70B = 53.4% params)
# 100% Full-Rank StochasticBf16Adafactor (3,491M / 3,697M = 94.4% trainable, ZERO LoRA!)
# + Pure Teacher Forward-KL (`ce_weight = 0.0`, ZERO Chat-SFT drift!)
# + Smooth Detached Focal-KL (`kl_focus_gamma = 0.25`, concentrates gradients on high-KL MMLU/knowledge tokens!)
# + 49.15M 100% Fresh Unseen High-Density Knowledge/Textbook Tokens (`--skip-lines 5000`)
#
# Starts directly from all-time 2x champion `olmoe-lrc-e32-fullrank-purekl20M/checkpoint-500`
# (`Avg8 = 0.6305, Beh7 = 0.6589, MMLU = 0.4313, Prose KL = 0.4784`).
# Places Student (17.8G) on cuda:1 (24G free) and Teacher (14.3G) on cuda:0 (19.6G free).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=/home/chenwh/miniconda3/envs/twyd/bin/python3.14

TEACHER=${TEACHER:-$HOME/models/OLMoE-1B-7B-0125-Instruct}
START_CKPT=${START_CKPT:-$ROOT/output/moe_lrc/olmoe-lrc-e32-fullrank-purekl20M/checkpoint-500}
OUT_DIR=${OUT_DIR:-$ROOT/output/moe_lrc/olmoe-lrc-e32-fullrank-focalpurekl50M}

DATA_FILES=(
  "$ROOT/data/pt_cosmopedia_v3_manifold_200M.jsonl"
  "$ROOT/data/pt_textbook_manifold_v2_200M.jsonl"
  "$ROOT/data/pt_knowledge.jsonl"
  "$ROOT/data/fw_score4_200M.jsonl"
)

STEPS=${STEPS:-1500}
SAVE_STEPS=${SAVE_STEPS:-500}
LR=${LR:-1.8e-3}
FOCUS_GAMMA=${FOCUS_GAMMA:-0.25}
SKIP_LINES=${SKIP_LINES:-5000}

mkdir -p "$OUT_DIR"

echo "[2x-scale50M] === Full-Rank Focal Pure-KL Scale-Up (${STEPS} steps = ~49.2M fresh tok) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$START_CKPT" \
  --out "$OUT_DIR" \
  --mode pt \
  --data "${DATA_FILES[@]}" \
  --skip-lines "$SKIP_LINES" \
  --teacher-device cuda:0 --student-device cuda:1 \
  --seq-len 1024 --batch-size 4 --grad-accum 8 \
  --max-steps "$STEPS" --warmup-steps 50 --save-steps "$SAVE_STEPS" --log-steps 20 \
  --lr "$LR" --attn-lr-scale 0.25 --router-lr-scale 0.25 \
  --lora-rank 0 --optimizer adafactor_sr \
  --kl-weight 1.0 --ce-weight 0.0 --kl-focus-gamma "$FOCUS_GAMMA" \
  --hidden-align-weight 0.15 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_DIR/train.log" 2>&1
echo "[2x-scale50M] Training finished rc=$? $(date '+%F %H:%M')"

CK_1000="$OUT_DIR/checkpoint-1000"
CK_1500="$OUT_DIR/checkpoint-${STEPS}"

echo "[2x-scale50M] === Parallel Dual-GPU PRESET=paper Evals (26,186 items each) $(date '+%F %H:%M') ==="
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=0 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_1000" "paper_olmoe_lrc_e32_fullrank_focalpurekl33M" \
  > "$ROOT/output/ev_olmoe_lrc_e32_fullrank_focalpurekl33M.log" 2>&1 &
PID0=$!

HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=1 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_1500" "paper_olmoe_lrc_e32_fullrank_focalpurekl50M" \
  > "$ROOT/output/ev_olmoe_lrc_e32_fullrank_focalpurekl50M.log" 2>&1 &
PID1=$!

wait "$PID0"; RC0=$?
wait "$PID1"; RC1=$?
echo "[2x-scale50M] ALL DONE rc0=$RC0 rc1=$RC1 $(date '+%F %H:%M')"
