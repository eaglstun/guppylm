"""Review pass for the long conversations: data_aq/long/chat.jsonl -> chat_reviewed.jsonl.

1. Mechanical: the creature calling the visitor by name between the introduction and the
   name question ("Cal, look!", "..., Cal."): the vocative is removed. A fact doubled in a
   memory answer ("Lena, Lena") is collapsed. Every change is logged in provenance.review.
2. Drops: rows whose exchange-2 line never states the detail (the recall would be unfair)
   and rows listed in experiments/v6/sources/long_drop_v1.json.
3. Measures, per memory question: how many tokens back the fact was last said. Recalls whose
   fact still leaks in between are kept (they are fine conversations) but counted as short.

    uv run --offline --python 3.10 --with tokenizers==0.23.3 python tools/aquarium/v6/long_review.py
"""

import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import long as lg  # noqa: E402

DROP = os.path.join(HERE, "..", "..", "..", "experiments", "v6", "sources", "long_drop_v1.json")


def has(word, text):
    return re.search(r"\b" + re.escape(word) + r"\b", text.lower()) is not None


def strip_vocative(text, name):
    n = re.escape(name)
    t = re.sub(r",\s*(?:my (?:friend|dear) )?" + n + r"(?=[.!?,])", "", text)  # "..., Cal." / "..., my friend Cal!"
    t = re.sub(r"^" + n + r",\s*(\w)", lambda m: m.group(1).upper(), t)  # "Cal, look!"
    t = re.sub(r"([.!?])\s+" + n + r",\s*(\w)", lambda m: m.group(1) + " " + m.group(2).upper(), t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def collapse_double(text, word):
    return re.sub(r"\b(" + re.escape(word) + r")\b(,\s*\1\b)+", r"\1", text, flags=re.I)


OPENERS = ["", "{c}, ", "Okay, ", "Hey {c}, ", "Here is a memory game. ", "Let me test you. ",
           "Before I go, ", "One more thing. ", "Quick question, {c}. ", "Now then, ", "I wonder. "]
NAME_CORES = ["do you remember my name?", "what is my name?", "can you remember what I am called?",
              "do you still know my name?", "what did I say my name was?", "who am I? Do you remember my name?",
              "can you say my name?"]
DETAIL_CORES = ["do you remember {ask}?", "can you remember {ask}?", "do you still know {ask}?",
                "can you tell me {ask}?", "I wonder if you remember {ask}."]
TAILS = ["", " I told you at the start.", " Think back.", " I said it a while ago.", " It was the first thing I told you."]
DETAIL_TAILS = ["", " I told you near the start.", " Think back.", " I mentioned it before.", " I said it a while ago."]


def recall_question(row_id, k, fact, creature, ask):
    """Varied wording for the templated memory questions: the curation step keeps at most 40
    rows sharing an identical user line, and the first templates repeated far more than that."""
    import random as _r
    r = _r.Random(row_id * 100 + k + 7)
    opener = r.choice(OPENERS).format(c=creature)
    core = r.choice(NAME_CORES if fact == "name" else DETAIL_CORES).format(ask=ask)
    tail = r.choice(TAILS if fact == "name" else DETAIL_TAILS)
    if fact == "name" and "first thing" in tail and k > 0:
        tail = " I told you when I said hello."
    text = opener + (core[0].upper() + core[1:] if not opener or opener.endswith(". ") else core) + tail
    return text


def chatml_positions(tok, row):
    """Token offset where each turn starts, lowercased as v6 trains."""
    text = f"<|im_start|>system\n{row['system']}<|im_end|>\n".lower()
    pos = []
    for t in row["turns"]:
        pos.append(len(tok.encode(text, add_special_tokens=False).ids))
        text += f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n".lower()
    return pos, len(tok.encode(text, add_special_tokens=False).ids)


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(lg.dl.DATA, "tokenizer.json"))
    drop = json.load(open(DROP)) if os.path.exists(DROP) else {"drop": []}
    drop_ids = {d["id"]: d["why"] for d in drop["drop"]}
    rows, seen = [], set()
    for line in open(lg.path("chat.jsonl")):
        r = json.loads(line)
        if r["id"] in seen:
            sys.exit(f"duplicate id {r['id']}")
        seen.add(r["id"])
        rows.append(r)
    out, dropped, stats = [], collections.Counter(), collections.Counter()
    distances = []
    for r in rows:
        p = r["provenance"]
        if r["id"] in drop_ids:
            dropped["listed: " + drop_ids[r["id"]]] += 1
            continue
        if not lg.states_detail(r["turns"][2]["content"], p["detail"]):
            dropped["detail never stated"] += 1
            continue
        visitor, key = p["visitor"], p["detail"]["key"]
        wrong = [v for v in lg.VISITOR_NAMES if v != visitor and v != r["name"]
                 and any(re.search(r"(?:^|,\s*)" + v + r"\s*[,.!?]|\b(?:I'm|I am|name is|called|you are)\s+" + v + r"\b",
                                   t["content"]) for t in r["turns"])]
        if wrong:
            dropped["another visitor's name used: " + ",".join(wrong)] += 1
            continue
        name_q = [rc["exchange"] for rc in p["recalls"] if rc["fact"] == "name"][0]
        log = []
        for i, t in enumerate(r["turns"]):
            k = i // 2 + 1
            c = t["content"]
            if t["role"] == "user" and k in p.get("templated_user_turns", []):
                rc = [x for x in p["recalls"] if x["exchange"] == k][0]
                fixed = recall_question(r["id"], k, rc["fact"], r["name"], p["detail"]["ask"])
                if fixed != c:
                    log.append({"turn": i, "why": "memory question reworded for variety", "from": c})
                    c = fixed
            if t["role"] == "assistant" and 1 < k < name_q:
                fixed = strip_vocative(c, visitor)
                if fixed != c:
                    log.append({"turn": i, "why": "vocative name before the name question", "from": c})
                    c = fixed
            for rc in p["recalls"]:
                if t["role"] == "assistant" and rc["exchange"] == k:
                    w = visitor if rc["fact"] == "name" else key
                    fixed = collapse_double(c, w)
                    if fixed != c:
                        log.append({"turn": i, "why": "fact doubled in the memory answer", "from": c})
                        c = fixed
            t["content"] = c
        if log:
            stats["rows changed"] += 1
            r["provenance"] = {**p, "review": {"changes": log}}
        pos, total = chatml_positions(tok, r)
        r["provenance"]["tokens"] = total
        recall_info = []
        for rc in p["recalls"]:
            w = visitor.lower() if rc["fact"] == "name" else key
            q = (rc["exchange"] - 1) * 2          # the visitor's memory question
            a = q + 1                              # the creature's answer
            last = max(i for i in range(q) if has(w, r["turns"][i]["content"])) if any(
                has(w, r["turns"][i]["content"]) for i in range(q)) else None
            ok_answer = has(w, r["turns"][a]["content"]) if a < len(r["turns"]) else False
            back = pos[a] - pos[last] if last is not None else None
            if a < len(pos) and pos[a] + 8 > 1024:
                stats["answers past 1024 tokens (truncated in training)"] += 1
            recall_info.append({"fact": rc["fact"], "answered": ok_answer, "tokens_back": back,
                                "last_said_turn": last})
            if back is not None:
                distances.append(back)
            stats[f"{rc['fact']} answered"] += ok_answer
        r["provenance"]["recall_check"] = recall_info
        out.append(r)
    with open(lg.path("chat_reviewed.jsonl"), "w") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    distances.sort()
    q = lambda f: distances[min(len(distances) - 1, int(f * len(distances)))]  # noqa: E731
    toks = sorted(r["provenance"]["tokens"] for r in out)
    report = {"rows_in": len(rows), "rows_out": len(out), "dropped": dict(dropped), **dict(stats),
              "recalls": len(distances), "tokens_back": {"p10": q(.1), "p50": q(.5), "p90": q(.9)},
              "recalls_over_256_back": sum(d > 256 for d in distances),
              "recalls_over_432_back": sum(d > 432 for d in distances),
              "row_tokens": {"p10": toks[len(toks) // 10], "p50": toks[len(toks) // 2], "max": toks[-1],
                             "over_1024": sum(t > 1024 for t in toks)},
              "drop_file_sha256": hashlib.sha256(open(DROP, "rb").read()).hexdigest() if os.path.exists(DROP) else None}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
