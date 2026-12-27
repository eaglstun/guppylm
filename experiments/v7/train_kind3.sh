#!/bin/zsh
# v7 third kindness run (adds lookalike pairs that need opposite answers): short run from the finished v6 on the picked herring set plus kind answers to plain sad lines for
# every trained creature (kindness.py). Dialogue draws: 12% herring, 18% kindness, the rest every creature's own rows.
# Keeps a copy every 500 steps. Run from the repository root; rerun it to continue after an interruption.
set -euo pipefail
B=runs/v7-k3/contract-v7-lowercase
INIT=runs/v6-guard/chat/model/best.pt
O=runs/v7-k3/chat/model
mkdir -p $O
for stop in 500 1000 1500 2000; do
  [[ -e $O/step-$stop.pt ]] && continue
  resume=()
  [[ -e $O/final.pt ]] && resume=(--resume $O/final.pt)
  caffeinate -i uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 \
    python -u -m tools.aquarium.v52.train \
    --train runs/v7-k3/train_A.json --development $B/development.json --historical $B/historical.json --data $B/data \
    --init $INIT --out $O \
    --steps 2000 --stop-after $stop --lr 1e-4 --warmup 100 --source-share herring=0.12 --source-share kindness=0.18 \
    --batch 32 --seq 1024 --eval-every 500 --seed 42 --device mps $resume >> runs/v7-k3/chat/train.log 2>&1
  cp $O/final.pt $O/step-$stop.pt
done
