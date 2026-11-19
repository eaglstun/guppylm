"""Dolphin conversations for v6: the Reader visits, a smart dolphin answers.

The user side is written live by the local Reader model (reader-7b-q8-ft, a Qwen2.5-7B
fine-tune, Apache-2.0) through Ollama, one line at a time, so each line answers what the
dolphin just said. The dolphin side is written by Claude (in-session or Haiku agents).
State lives in DATA/dolphin/state/<id>.json; finished rows are appended to
DATA/dolphin/chat.jsonl in the data_aq row format. Every command is safe to rerun.

    python3 tools/aquarium/v6/dolphin.py specs --n 160      # DATA/dolphin/specs.jsonl
    python3 tools/aquarium/v6/dolphin.py ids --part 0/8     # spec ids for one writer
    python3 tools/aquarium/v6/dolphin.py start --id 61000000
        -> prints the brief and the Reader's first line (or the pending line on rerun)
    python3 tools/aquarium/v6/dolphin.py turn --id 61000000 --text "the dolphin's reply"
        -> REJECT <reason> (nothing saved), the Reader's next line, or DONE
    python3 tools/aquarium/v6/dolphin.py status
    python3 tools/aquarium/v6/dolphin.py review   # chat.jsonl + review file -> chat_reviewed.jsonl
"""

import argparse
import fcntl
import json
import os
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from personas import NAMES, PERSONAS, TOPICS, system_prompt  # noqa: E402

DATA = os.environ.get("AQ_DATA", "/Users/eeaglstun/Documents/dev/guppylm-exp-aquarium/data_aq")
D = os.path.join(DATA, "dolphin")
READER = "reader-7b-q8-ft:latest"
URL = os.environ.get("OLLAMA_CHAT_URL", "http://127.0.0.1:11434/api/chat")
FIRST_ID = 61_000_000
PARTNER = "a visiting professor"
VERSION = "v6.dolphin/v1"

DOLPHIN_TOPICS = [
    "the whistle that is the dolphin's own name", "seeing with sound (echolocation)",
    "using a sea sponge as a tool to dig for food", "seeing itself in a mirror",
    "sleeping with half of its brain awake", "a puzzle or a riddle the dolphin invents",
    "counting and numbers", "how the pod decides where to go", "teaching a young dolphin",
    "blowing bubble rings and playing with them", "remembering an old friend from long ago",
    "what words mean, and whether clicks are words", "how a dolphin breathes and holds its breath",
    "surfing the waves near boats", "working together to catch fish", "what the professor studies",
    "whether the dolphin can tell what the professor is feeling", "a game with a piece of seaweed",
]
DOLPHIN_NAMES = ["Echo", "Click", "Sonar", "Puzzle", "Riddle", "Whistle", "Spinner", "Ripple",
                 "Professor", "Clever", "Sprocket", "Quill", "Delphi", "Marlowe", "Juno"]


def reader_brief(spec):
    return (f"You are The Reader In Cultural Theory, an academic, and you are visiting {spec['name']}, a "
            f"bottlenose dolphin who is very clever. You want to talk about: {spec['topic']}. "
            f"Write ONLY your next spoken line to {spec['name']}: one to three short sentences in plain "
            "everyday words. No footnotes, no citations, no stage directions, no quotation marks, no lists. "
            "Be curious and answer what the dolphin just said. You may be a little pompous, but keep it short.")


def path(*p):
    return os.path.join(D, *p)


def load_specs():
    return {s["id"]: s for s in map(json.loads, open(path("specs.jsonl")))}


def specs(a):
    if os.path.exists(path("specs.jsonl")):
        sys.exit("specs.jsonl exists; refusing to overwrite")
    os.makedirs(path("state"), exist_ok=True)
    rng = random.Random(a.seed)
    with open(path("specs.jsonl"), "w") as f:
        for i in range(a.n):
            r = random.Random(rng.random())
            name = r.choice(DOLPHIN_NAMES + NAMES)
            topic = r.choice(DOLPHIN_TOPICS) if r.random() < 0.75 else r.choice(TOPICS)
            exchanges = r.choices([3, 4, 5, 6, 7, 8, 9, 10, 11, 12], weights=[2, 3, 3, 3, 3, 3, 2, 2, 1, 1])[0]
            f.write(json.dumps({"id": FIRST_ID + i, "persona": "dolphin", "name": name, "user_kind": "human",
                                "partner": PARTNER, "topic": topic, "thing": None, "exchanges": exchanges,
                                "system": system_prompt(r, "dolphin", name, PARTNER)}) + "\n")
    print(f"{a.n} specs -> {path('specs.jsonl')}")


def tidy_visitor(t):
    """Punctuation repairs shared by clean_reader and review: comma runs left by dash
    replacement, the Reader's ' : <commentary>' tails, and trailing colons."""
    t = re.sub(r"\s+:\s+.*$", "", t)
    t = re.sub(r"\s*:\s*$", "", t)
    t = re.sub(r",{2,}", ",", t)
    t = re.sub(r"([?!.]),\s*(\w)", lambda m: m.group(1) + " " + m.group(2).upper(), t)
    return t.strip()


def clean_reader(text, name):
    t = text.strip()
    t = re.sub(r"^\s*(the reader|reader|me|professor|visitor)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"\[[^\]]*\]", "", t)  # citations
    t = re.sub(r"\*([^*]*)\*|\(([^)]*)\)", lambda m: m.group(1) or m.group(2) or "", t)  # unwrap, keep the words
    t = t.replace("—", ", ").replace("–", ", ").replace("“", "").replace("”", "").replace('"', "")
    t = re.sub(r"\s+,", ",", re.sub(r"\s+", " ", t)).strip(" ,")
    return tidy_visitor(t)


def reader_ok(t, name):
    words = t.split()
    if not 2 <= len(words) <= 45 or len(re.findall(r"[.!?]+(\s|$)", t)) > 3:
        return "length"
    if re.search(r"[^\x00-\x7f’‘…]", t):
        return "non-English or special characters"
    if re.search(r"\s[.,!?]|\b(the professor|she said|he said|nodded|smiled)\b", t, re.I):
        return "hole or narration"
    if re.search(r"footnote|\bibid\b|\bcf\.|\d{4}|\bAI\b|language model|" + re.escape(name) + r" says", t, re.I):
        return "academic or meta text"
    return None


def reader_line(spec, turns):
    msgs = [{"role": "system", "content": reader_brief(spec)}]
    if not turns:
        msgs.append({"role": "user", "content": f"({spec['name']} swims over to you.) Begin the conversation."})
    for t in turns:  # roles reversed: the Reader is the assistant here
        msgs.append({"role": "assistant", "content": t["content"]} if t["role"] == "user"
                    else {"role": "user", "content": f"{spec['name']} says: {t['content']}"})
    last = None
    for attempt in range(6):
        body = {"model": READER, "stream": False, "think": False, "messages": msgs,
                "options": {"temperature": 0.8 + 0.05 * attempt, "num_predict": 120, "seed": spec["id"] + attempt}}
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        raw = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
        line = clean_reader(raw, spec["name"])
        last = reader_ok(line, spec["name"])
        if not last:
            return line, attempt
    sys.exit(f"Reader failed 6 times for {spec['id']} ({last})")


def dolphin_reject(text, spec):
    t = text.strip()
    words = t.split()
    if not 3 <= len(words) <= 70:
        return f"{len(words)} words; use 3 to 70"
    if "—" in t or "–" in t:
        return "no em or en dashes; use commas or periods"
    if "*" in t or re.search(r"\([^)]*\)", t):
        return "no stage directions"
    if re.search(r"\bAI\b|language model|assistant|chatbot", t, re.I):
        return "no AI talk"
    if re.search(r"brilliant,? curious,? and funny", t, re.I):
        return "do not recite the trait list from the system prompt"
    if any(ord(c) > 0x2019 and c not in "…" for c in t):
        return "plain text only, no emoji or special symbols"
    return None


def state_path(i):
    return path("state", f"{i}.json")


def save(st):
    tmp = state_path(st["id"]) + ".tmp"
    json.dump(st, open(tmp, "w"), ensure_ascii=False)
    os.replace(tmp, state_path(st["id"]))


def finish(st, spec):
    row = {k: spec[k] for k in ("id", "persona", "name", "user_kind", "partner", "topic", "thing", "exchanges", "system")}
    row["turns"] = st["turns"]
    row["provenance"] = {"generator": VERSION, "user_turns": {"author": "reader", "model": READER},
                         "assistant_turns": {"author": st.get("author", "claude")},
                         "reader_retries": st["retries"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(path("chat.jsonl"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    st["done"] = True
    save(st)


def start(a):
    spec = load_specs()[a.id]
    if os.path.exists(state_path(a.id)):
        st = json.load(open(state_path(a.id)))
    else:
        line, tries = reader_line(spec, [])
        st = {"id": a.id, "turns": [{"role": "user", "content": line}], "retries": [tries], "done": False,
              "author": a.author}
        save(st)
    if st["done"]:
        print("DONE (already finished)")
        return
    print(f"DOLPHIN: {spec['name']}. SYSTEM: {spec['system']}")
    print(f"TOPIC: {spec['topic']}. EXCHANGES: {len(st['turns']) // 2 + 1} of {spec['exchanges']}")
    for t in st["turns"]:
        print(("VISITOR: " if t["role"] == "user" else f"{spec['name'].upper()}: ") + t["content"])


def turn(a):
    spec = load_specs()[a.id]
    st = json.load(open(state_path(a.id)))
    if st["done"]:
        print("DONE (already finished)")
        return
    why = dolphin_reject(a.text, spec)
    if why:
        print(f"REJECT {why}")
        return
    st["turns"].append({"role": "assistant", "content": a.text.strip()})
    if len(st["turns"]) // 2 >= spec["exchanges"]:
        finish(st, spec)
        print("DONE")
        return
    line, tries = reader_line(spec, st["turns"])
    st["turns"].append({"role": "user", "content": line})
    st["retries"].append(tries)
    save(st)
    print(f"VISITOR ({len(st['turns']) // 2 + 1} of {spec['exchanges']}): {line}")


def ids(a):
    k, n = map(int, a.part.split("/"))
    print(" ".join(str(i) for i in sorted(load_specs())[k::n]))


def status(a):
    sp = load_specs()
    states = [json.load(open(state_path(i))) for i in sp if os.path.exists(state_path(i))]
    done = sum(s["done"] for s in states)
    rows = sum(1 for _ in open(path("chat.jsonl"))) if os.path.exists(path("chat.jsonl")) else 0
    print(f"{len(sp)} specs, {len(states)} started, {done} done, {rows} rows in chat.jsonl")


REVIEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "v6", "sources",
                      "dolphin_review_v1.json")


def review(a):
    """chat.jsonl -> chat_reviewed.jsonl: mechanical visitor-line repairs, then the pinned
    hand edits in experiments/v6/sources/dolphin_review_v1.json. Every change is logged in
    provenance.review with the text it replaced."""
    import hashlib
    spec = json.load(open(REVIEW))
    edits = {}
    for e in spec["edits"]:
        edits.setdefault((e["id"], e["turn"]), []).append(e)
    used, out = set(), []
    for line in open(path("chat.jsonl")):
        r = json.loads(line)
        log = []
        for t, turn in enumerate(r["turns"]):
            c = turn["content"]
            if turn["role"] == "user":
                fixed = tidy_visitor(c)
                if fixed != c:
                    log.append({"turn": t, "why": "mechanical", "from": c})
                    c = fixed
            for e in edits.get((r["id"], t), []):
                if e["from"] not in c:
                    sys.exit(f"edit does not match {r['id']}:{t}: {e['from']!r}")
                log.append({"turn": t, "why": e["why"], "from": c})
                c = c.replace(e["from"], e["to"], 1)
                used.add(id(e))
            turn["content"] = c
        if log:
            r["provenance"] = {**r["provenance"], "review": {
                "file_sha256": hashlib.sha256(open(REVIEW, "rb").read()).hexdigest(), "changes": log}}
        out.append(r)
    missing = [e for e in spec["edits"] if id(e) not in used]
    if missing:
        sys.exit(f"{len(missing)} edits matched no row: {missing[:2]}")
    with open(path("chat_reviewed.jsonl"), "w") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    changed = sum("review" in r["provenance"] for r in out)
    print(f"{len(out)} rows, {changed} changed -> {path('chat_reviewed.jsonl')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["specs", "ids", "start", "turn", "status", "review"])
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--id", type=int)
    ap.add_argument("--text")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--author", default="claude")
    a = ap.parse_args()
    {"specs": specs, "ids": ids, "start": start, "turn": turn, "status": status, "review": review}[a.cmd](a)
