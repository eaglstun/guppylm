#!/bin/zsh
# Build the v7 training set: the v6 chain (experiments/v6/build.sh) plus the herring.
# Run from the repository root. Every step refuses to overwrite its output directory.
set -euo pipefail
AQ=${AQ:-/Users/eeaglstun/Documents/dev/guppylm-exp-aquarium}
TOK="$AQ/data_aq/tokenizer.json"
R=${R:-runs/v7}
# The long conversations (tools/aquarium/v6/long.py, reviewed by long_review.py). Set LONG= to
# build without them.
LONG=${LONG---extra-source long=experiments/v6/sources/long_v1_reviewed.jsonl}
# Kind answers to plain sad lines (tools/aquarium/v7/kindness.py). Off by default, so earlier sets rebuild unchanged.
KIND=${KIND-}
py() { uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 python "$@"; }

# 1. Splits, curation v3, and train-only extras. Vocabulary rows join here rather than in a
#    separate pass; responsive (step 4) removes them again, as it did in v5.2.
py -m tools.aquarium.v52.prepare --data "$AQ/data_aq" --out $R/contract-v7-prepare \
  --family family/chat_v6.jsonl --seq 1024 --visitor-name-guard \
  --extra-source talkie=experiments/v6/sources/talkie_whimsy_v1_reviewed.jsonl \
  --extra-source talkie_vocabulary=tools/aquarium/v52/rewrites/talkie_vocabulary_v1.jsonl \
  --extra-source dolphin=experiments/v6/sources/dolphin_v1_reviewed.jsonl \
  --extra-source herring=experiments/v7/sources/herring_v1.jsonl \
  ${=LONG} ${=KIND}
# 2. Uppercase stress rows.
py -m tools.aquarium.v52.uppercase --base $R/contract-v7-prepare --out $R/contract-v7-uppercase \
  --contexts 20 --scenarios tools/aquarium/v52/rewrites/uppercase_v2.jsonl --version uppercase_v2 \
  --tokenizer "$TOK"
# 3. Reviewed Talkie context rows.
py -m tools.aquarium.v52.append_context --base $R/contract-v7-uppercase --out $R/contract-v7-context
# 4. Responsive pairs. All 13 reviewed quarantine rows are present, so no --allow-absent:
#    a stale decision should fail loudly.
py -m tools.aquarium.v52.responsive --base $R/contract-v7-context --out $R/contract-v7-responsive
# 5. Word meanings, habitat prompts, grounded copy, casing pairs.
py -m tools.aquarium.v52.revise_data --base $R/contract-v7-responsive --out $R/contract-v7-reviewed \
  --tokenizer "$TOK"
# 6. Lowercase, plus the carry-forward conversations (14: the Qwen2.5 family row, id 50009104, is dropped).
py -m tools.aquarium.v52.lowercase --base $R/contract-v7-reviewed --out $R/contract-v7-lowercase \
  --data "$AQ/data_aq" --carry experiments/v6/sources/carry-forward-v6.jsonl
