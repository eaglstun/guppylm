#!/bin/zsh
# Build the v6 training set: the v5.2 chain with the Qwen3-only family file and the dolphin.
# Run from the repository root. Every step refuses to overwrite its output directory.
set -euo pipefail
AQ=${AQ:-/Users/eeaglstun/Documents/dev/guppylm-exp-aquarium}
TOK="$AQ/data_aq/tokenizer.json"
R=${R:-runs/v6}
# The long conversations (tools/aquarium/v6/long.py, reviewed by long_review.py). Set LONG= to
# build without them, as runs/v6 (the stage 3 baseline) was built.
LONG=${LONG---extra-source long=experiments/v6/sources/long_v1_reviewed.jsonl}
py() { uv run --offline --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6 python "$@"; }

# 1. Splits, curation v3, and train-only extras. Vocabulary rows join here rather than in a
#    separate pass; responsive (step 4) removes them again, as it did in v5.2.
py -m tools.aquarium.v52.prepare --data "$AQ/data_aq" --out $R/contract-v6-prepare \
  --family family/chat_v6.jsonl --seq 1024 --visitor-name-guard \
  --extra-source talkie=experiments/v6/sources/talkie_whimsy_v1_reviewed.jsonl \
  --extra-source talkie_vocabulary=tools/aquarium/v52/rewrites/talkie_vocabulary_v1.jsonl \
  --extra-source dolphin=experiments/v6/sources/dolphin_v1_reviewed.jsonl \
  ${=LONG}
# 2. Uppercase stress rows.
py -m tools.aquarium.v52.uppercase --base $R/contract-v6-prepare --out $R/contract-v6-uppercase \
  --contexts 20 --scenarios tools/aquarium/v52/rewrites/uppercase_v2.jsonl --version uppercase_v2 \
  --tokenizer "$TOK"
# 3. Reviewed Talkie context rows.
py -m tools.aquarium.v52.append_context --base $R/contract-v6-uppercase --out $R/contract-v6-context
# 4. Responsive pairs. All 13 reviewed quarantine rows are present, so no --allow-absent:
#    a stale decision should fail loudly.
py -m tools.aquarium.v52.responsive --base $R/contract-v6-context --out $R/contract-v6-responsive
# 5. Word meanings, habitat prompts, grounded copy, casing pairs.
py -m tools.aquarium.v52.revise_data --base $R/contract-v6-responsive --out $R/contract-v6-reviewed \
  --tokenizer "$TOK"
# 6. Lowercase, plus the carry-forward conversations (14: the Qwen2.5 family row, id 50009104, is dropped).
py -m tools.aquarium.v52.lowercase --base $R/contract-v6-reviewed --out $R/contract-v6-lowercase \
  --data "$AQ/data_aq" --carry experiments/v6/sources/carry-forward-v6.jsonl
