"""fit_chat in tools/aquarium/hf/chat.py must match fitChat in web/guppy.js case for case.

    node experiments/v6/release/fit_cases.mjs
    uv run --with torch --with tokenizers python experiments/v6/release/fit_check.py
"""
import json
import sys

from tokenizers import Tokenizer

sys.path.insert(0, "tools/aquarium/hf")
from chat import fit_chat  # noqa: E402

tok = Tokenizer.from_file("web/model/tokenizer.json")
data = json.load(open("runs/v6-release/fit_cases.json"))
for i, c in enumerate(data["cases"]):
    ids, skip = fit_chat(tok, data["system"], c["turns"], c["room"], c["skip_in"])
    assert skip == c["skip"], (i, skip, c["skip"])
    assert ids == c["ids"], (i, len(ids), len(c["ids"]))
print(f"{len(data['cases'])} cases match")
