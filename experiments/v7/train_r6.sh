#!/bin/zsh
# v7 stage 3, round 6: stitched herring conversations replaced by connected ones
# (herring_talks.py). Same settings as rounds 3 to 5 (no --source-share).
# Run from the repository root. To continue an interrupted run:
#   zsh experiments/v7/train_r6.sh --resume runs/v7-r6/chat/model/final.pt
set -euo pipefail
AQ=${AQ:-/Users/eeaglstun/Documents/dev/guppylm-exp-aquarium}
D=runs/v7-r6/contract-v7-lowercase
mkdir -p runs/v7-r6/chat
caffeinate -i uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 \
  python -u -m tools.aquarium.v52.train \
  --train $D/train_A.json --development $D/development.json --historical $D/historical.json --data $D/data \
  --init "$AQ/runs/v6-td-1024/best.pt" --out runs/v7-r6/chat/model \
  --steps 15000 --batch 32 --seq 1024 --eval-every 1000 --seed 42 --device mps "$@" >> runs/v7-r6/chat/train.log 2>&1
