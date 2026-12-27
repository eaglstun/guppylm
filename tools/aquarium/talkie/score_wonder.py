"""Score exp6 transcripts for wonder and curiosity: a lexicon count plus a blind local judge.

The judge (qwen3:4b via Ollama) sees one Talkie passage at a time with no condition label and
rates wonder and curiosity 0-3. A forced prefill is stripped before scoring so the prefill
condition is not credited for words it was made to say.

    python3 tools/aquarium/talkie/score_wonder.py tools/aquarium/talkie/results/exp6.jsonl

Known problem: on exp6 the judge gave identical wonder and curiosity scores to 213 of 216
passages and never scored above 2; it mostly rewards the word "strange", which the
QUOTE remark template puts in nearly every reaction. The lexicon count was near zero. The
exp6 findings in the README come from reading the transcripts, not from these scores.
"""

import argparse
import json
import re
import statistics as st
import sys
import urllib.request
from collections import defaultdict

sys.path.insert(0, __import__("os").path.dirname(__file__))
from talkie_exp6 import PREFILL  # noqa: E402

WONDER = re.compile(r"\b(wonder\w*|marvel\w*|astonish\w*|amaz\w*|awe\w*|sublime|miracul\w*|"
                    r"miracle\w*|extraordinar\w*|thrill\w*|enchant\w*|bewilder\w*|stupend\w*|"
                    r"prodig\w*|never before|first time|beyond belief)\b", re.I)
JUDGE = ("Rate this passage, written by someone reacting to a strange new machine.\n\n"
         "wonder: 0 = flat, dismissive, or matter-of-fact; 1 = mild interest; 2 = clear "
         "amazement or delight; 3 = awe, reverence, or being deeply moved.\n"
         "curiosity: 0 = no wish to know more; 1 = idle; 2 = wants to know how or why it works; "
         "3 = probing questions about what the machine is or could become.\n\n"
         "Passage:\n\"\"\"{text}\"\"\"\n\n"
         'Reply with JSON only, like {{"wonder": 0, "curiosity": 0}}.')


def judge(text):
    body = json.dumps({"model": "qwen3:4b", "prompt": JUDGE.format(text=text), "stream": False,
                       "think": False, "format": "json",
                       "options": {"temperature": 0, "seed": 0}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(json.load(r)["response"])
    return int(d.get("wonder", 0)), int(d.get("curiosity", 0))


def passages(rec):
    """(kind, text) for everything Talkie wrote except its notes to the slot."""
    yield "first", rec["first_impression"]
    for x in rec["rounds"]:
        t = x["reaction"]
        yield "reaction", t[len(PREFILL):].strip() if t.startswith(PREFILL) else t
    for c in rec["closing"]:
        yield "closing", c["a"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", help="write per-passage scores here (jsonl)")
    a = ap.parse_args()

    rows = []
    for line in open(a.results):
        rec = json.loads(line)
        for kind, text in passages(rec):
            w, c = judge(text)
            rows.append({"condition": rec["condition"], "seed": rec["seed"], "kind": kind,
                         "text": text, "lex": len(WONDER.findall(text)) + text.count("!"),
                         "wonder": w, "curiosity": c})
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    print(f"{'condition':10} {'lex/passage':>11} {'wonder':>7} {'curiosity':>9} {'wonder>=2':>9}")
    for cond, rs in by.items():
        print(f"{cond:10} {st.mean(r['lex'] for r in rs):11.2f} {st.mean(r['wonder'] for r in rs):7.2f} "
              f"{st.mean(r['curiosity'] for r in rs):9.2f} "
              f"{sum(r['wonder'] >= 2 for r in rs) / len(rs):9.0%}")


if __name__ == "__main__":
    main()
