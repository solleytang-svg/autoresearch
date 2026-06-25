#!/usr/bin/env bash
# Minimal reproduction of "Attention Is All You Need" (arXiv:1706.03762).
# Trains a small, paper-faithful Transformer on a synthetic sequence-copy task
# (CPU-only, a few minutes) and writes EVAL.md at the repo root.
set -euo pipefail

echo "== Installing PyTorch (CPU) =="
python -m pip install --quiet --upgrade pip
python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu \
  || python -m pip install --quiet torch

echo "== Training minimal Transformer on copy task =="
cd "$(dirname "$0")/transformer_min"
# run.sh lives at repo root; EVAL.md / artifacts must land at repo root, so
# point the script back up one level for outputs.
python train.py \
  --vocab 24 --seq-len 10 \
  --d-model 128 --n-heads 8 --d-ff 512 --n-layers 2 \
  --batch 64 --steps-per-epoch 50 --epochs 20 --warmup 400 \
  --artifacts ../.openresearch/artifacts

# EVAL.md is written by train.py to cwd (transformer_min/). Copy it to the repo
# root (the comparable result file) AND into .openresearch/artifacts/ so it is
# synced to storage and readable via `orx artifact <runId> EVAL.md`.
cp -f EVAL.md ../.openresearch/artifacts/EVAL.md
mv -f EVAL.md ../EVAL.md
echo "== Done. EVAL.md written to repo root and artifacts. =="
