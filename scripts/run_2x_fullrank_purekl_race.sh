#!/usr/bin/env bash
# New Road B: 100% Full-Rank StochasticBf16Adafactor (3.49B / 3.70B = 94.4% trainable, ZERO LoRA!)
# + Pure Teacher Forward-KL (`ce_weight = 0.0`, ZERO Chat-SFT overfitting!)
# + 4-Corpus High-Density Plain-Text Knowledge & Textbook Mix
#
# Head-to-Head 2x (3.70B) Architecture Showdown:
#   Arm 1 (`LRC-2x FullRank PureKL`)  : E=32, d_ff=1024, k=8 (1.3B active) from `rec20M` (Avg8 0.6216) -> 600 steps (19.7M tok)
#   Arm 2 (`FineW-2x FullRank PureKL`): E=64, d_ff=512,  k=8 (0.9B active, 64/64 exact Teacher routers!) from `olmoe-finew-e64-d512` (Avg8 0.5743) -> 450 steps (14.7M tok)
#   Eval                              : Parallel Dual-GPU PRESET=paper (26,186 items) on BOTH 100% native models!
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=/home/chenwh/miniconda3/envs/twyd/bin/python3.14

TEACHER=${TEACHER:-$HOME/models/OLMoE-1B-7B-0125-Instruct}
START_LRC=${START_LRC:-$ROOT/output/moe_lrc/olmoe-lrc-v2-e32-rec20M/checkpoint-600}
START_FINEW=${START_FINEW:-$ROOT/output/moe_lrc/olmoe-finew-e64-d512}

OUT_LRC=${OUT_LRC:-$ROOT/output/moe_lrc/olmoe-lrc-e32-fullrank-purekl20M}
OUT_FINEW=${OUT_FINEW:-$ROOT/output/moe_lrc/olmoe-finew-e64-d512-fullrank-purekl15M}

DATA_FILES=(
  "$ROOT/data/pt_cosmopedia_v3_manifold_200M.jsonl"
  "$ROOT/data/pt_textbook_manifold_v2_200M.jsonl"
  "$ROOT/data/pt_knowledge.jsonl"
  "$ROOT/data/fw_score4_200M.jsonl"
)

STEPS_LRC=${STEPS_LRC:-500}
STEPS_FINEW=${STEPS_FINEW:-400}
LR_LRC=${LR_LRC:-1.5e-3}
LR_FINEW=${LR_FINEW:-2.0e-3}
BS=${BS:-4}
GA=${GA:-8}

mkdir -p "$OUT_LRC" "$OUT_FINEW"

echo "[2x-fullrank-purekl] === Arm 1: LRC-2x (E=32 d=1024) 100% Full-Rank Pure-KL (${STEPS_LRC} steps) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$START_LRC" \
  --out "$OUT_LRC" \
  --mode pt \
  --data "${DATA_FILES[@]}" \
  --teacher-device cuda:1 --student-device cuda:0 \
  --seq-len 1024 --batch-size "$BS" --grad-accum "$GA" \
  --max-steps "$STEPS_LRC" --warmup-steps 30 --save-steps 250 --log-steps 20 \
  --lr "$LR_LRC" --attn-lr-scale 0.25 --router-lr-scale 0.25 \
  --lora-rank 0 --optimizer adafactor_sr \
  --kl-weight 1.0 --ce-weight 0.0 --hidden-align-weight 0.2 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_LRC/train.log" 2>&1
echo "[2x-fullrank-purekl] Arm 1 finished rc=$? $(date '+%F %H:%M')"

echo "[2x-fullrank-purekl] === Arm 2: FineW-2x (E=64 d=512) 100% Full-Rank Pure-KL (${STEPS_FINEW} steps) $(date '+%F %H:%M') ==="
OMP_NUM_THREADS=12 "$PY" -u "$ROOT/scripts/train_moe_lrc_recover.py" \
  --teacher "$TEACHER" \
  --student "$START_FINEW" \
  --out "$OUT_FINEW" \
  --mode pt \
  --data "${DATA_FILES[@]}" \
  --teacher-device cuda:1 --student-device cuda:0 \
  --seq-len 1024 --batch-size "$BS" --grad-accum "$GA" \
  --max-steps "$STEPS_FINEW" --warmup-steps 30 --save-steps "$STEPS_FINEW" --log-steps 20 \
  --lr "$LR_FINEW" --attn-lr-scale 0.25 --router-lr-scale 0.15 \
  --lora-rank 0 --optimizer adafactor_sr \
  --kl-weight 1.0 --ce-weight 0.0 --hidden-align-weight 0.2 --hidden-align-layers 3,7,11,15 \
  --router-kl-weight 0.0 --aux-loss-weight 0.01 \
  --kl-topk 256 --kl-temp 1.0 --trainable-scope all_no_embed \
  --no-cpu-offload --async-teacher \
  > "$OUT_FINEW/train.log" 2>&1
echo "[2x-fullrank-purekl] Arm 2 finished rc=$? $(date '+%F %H:%M')"

CK_LRC="$OUT_LRC/checkpoint-${STEPS_LRC}"
CK_FINEW="$OUT_FINEW/checkpoint-${STEPS_FINEW}"

echo "[2x-fullrank-purekl] === Parallel Dual-GPU PRESET=paper Evals (26,186 items each) $(date '+%F %H:%M') ==="
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=0 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_LRC" "paper_olmoe_lrc_e32_fullrank_purekl20M" \
  > "$ROOT/output/ev_olmoe_lrc_e32_fullrank_purekl20M.log" 2>&1 &
PID0=$!

HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EXPERTS_IMPL=eager PRESET=paper GPU=1 BATCH=16 \
  bash "$ROOT/scripts/run_lm_eval.sh" "$CK_FINEW" "paper_olmoe_finew_e64_d512_fullrank_purekl15M" \
  > "$ROOT/output/ev_olmoe_finew_e64_d512_fullrank_purekl15M.log" 2>&1 &
PID1=$!

wait "$PID0"; RC0=$?
wait "$PID1"; RC1=$?
echo "[2x-fullrank-purekl] ALL DONE rc0=$RC0 rc1=$RC1 $(date '+%F %H:%M')"
