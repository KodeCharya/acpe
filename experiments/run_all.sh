#!/usr/bin/env bash
# ACPE - full reproducible experiment pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/acpe_bench}
SEED_A=${SEED_A:-20261116}
SEED_B=${SEED_B:-20261117}
REPS_MAIN=${REPS_MAIN:-21}
REPS_TRAIN=${REPS_TRAIN:-15}
REPS_EXP=${REPS_EXP:-15}

mkdir -p results/raw results/charts

echo "[1/8] hardware profile"
$BIN hardware --out-dir results

echo "[2/8] training measurements + model fit"
$BIN train --out-dir results --raw-dir results/raw --reps "$REPS_TRAIN" --seed "$SEED_A"

echo "[3/8] held-out evaluation session A"
$BIN eval --out-dir results --raw-dir results/raw --session A \
  --model results/model.txt --best-fixed results/best_fixed.txt \
  --reps "$REPS_MAIN" --seed "$SEED_A"

echo "[4/8] held-out evaluation session B (repeatability)"
$BIN eval --out-dir results --raw-dir results/raw --session B \
  --model results/model.txt --best-fixed results/best_fixed.txt \
  --reps "$REPS_MAIN" --seed "$SEED_B"

echo "[5/8] E1, E2, E3, E4"
$BIN e1 --raw-dir results/raw --session exp --reps "$REPS_EXP" --seed "$SEED_A"
$BIN e2 --raw-dir results/raw --session exp --reps "$REPS_EXP" --seed "$SEED_A"
$BIN e3 --raw-dir results/raw --session exp --reps "$REPS_EXP" --seed "$SEED_A"
$BIN e4 --raw-dir results/raw --session exp --reps "$REPS_EXP" --seed "$SEED_A"

echo "[6/8] E7 scaling, E8 memory pressure"
$BIN e7 --raw-dir results/raw --session exp --reps "$REPS_EXP" --seed "$SEED_A"
$BIN e8 --raw-dir results/raw --session "$SEED_A" \
  --best-fixed results/best_fixed.txt --reps "$REPS_EXP" --seed "$SEED_A"

echo "[7/8] statistical analysis"
python3 analysis/analyze.py

echo "[8/8] independent verification"
python3 verify/verify.py

echo "done: results/report.md, results/analysis.json, results/verification.json"
