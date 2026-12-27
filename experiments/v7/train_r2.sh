#!/bin/zsh
# v7 stage 3, round 2: 600 herring conversations, and herring rows take 5% of dialogue draws
# (about 1% in round 1). Everything else follows train.sh. Note that --source-share makes the
# trainer sample all dialogue with replacement instead of in shuffled passes.
# Run from the repository root. To continue an interrupted run:
#   zsh experiments/v7/train_r2.sh --resume runs/v7-r2/chat/model/final.pt
set -euo pipefail
AQ=${AQ:-/Users/eeaglstun/Documents/dev/guppylm-exp-aquarium}
D=runs/v7-r2/contract-v7-lowercase
mkdir -p runs/v7-r2/chat
caffeinate -i uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 \
  python -u -m tools.aquarium.v52.train \
  --train $D/train_A.json --development $D/development.json --historical $D/historical.json --data $D/data \
  --init "$AQ/runs/v6-td-1024/best.pt" --out runs/v7-r2/chat/model \
  --source-share herring=0.05 \
  --steps 15000 --batch 32 --seq 1024 --eval-every 1000 --seed 42 --device mps "$@" >> runs/v7-r2/chat/train.log 2>&1
