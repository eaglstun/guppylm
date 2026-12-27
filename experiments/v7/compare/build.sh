#!/bin/zsh
# Private side-by-side chat: the live v6 and the third kindness run. Builds runs/v7-compare/ (gitignored) and serves it to this
# Mac only. Run from the repository root:  zsh experiments/v7/compare/build.sh [build|serve]
set -euo pipefail
O=runs/v7-compare
if [[ ${1:-build} == build ]]; then
  mkdir -p $O/v6
  uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 \
    python tools/aquarium/export_web.py runs/v7-k3/chat/model/step-2000.pt --tokenizer web/model/tokenizer.json --out $O/k3
  cp web/model/{guppy.bin,tokenizer.json} $O/v6/
  cp -R web/art $O/
  cp web/guppy.js experiments/v7/compare/{index.html,worker.js} $O/
else
  exec python3 -m http.server 8817 --bind 127.0.0.1 --directory $O
fi
