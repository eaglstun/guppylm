"""Long conversations for v6's 1024-token context, with facts recalled from far back.

Each conversation runs 8 to 12 exchanges. The visitor gives their name in exchange 1 and one
personal detail in exchange 2. Late in the conversation the visitor asks the creature to
remember each of them, without repeating the answer, so the reply has to reach back past
most of the context. The visitor is written live by the local Reader model (reader-7b-q8-ft,
Qwen2.5-7B fine-tune, Apache-2.0); the creature by Claude (in-session or Haiku agents).
Same workflow as dolphin.py; state in DATA/long/state/<id>.json, rows in DATA/long/chat.jsonl.

    python3 tools/aquarium/v6/long.py specs --n 640
    python3 tools/aquarium/v6/long.py ids --part 0/32
    python3 tools/aquarium/v6/long.py start --id 62000000
    python3 tools/aquarium/v6/long.py turn --id 62000000 --text "the creature's reply"
    python3 tools/aquarium/v6/long.py status
"""

import argparse
import fcntl
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import dolphin as dl  # noqa: E402
from personas import (CREATURE_USERS, HUMAN_USERS, NAMES, PERSONAS, TOPICS,  # noqa: E402
                      TRAIN_PERSONAS, system_prompt)

D = os.path.join(dl.DATA, "long")
FIRST_ID = 62_000_000
VERSION = "v6.long/v1"

VISITOR_NAMES = """Ada Ben Cleo Dev Elsie Farid Gus Hana Ivo Jun Kit Lena Milo Nia Omar Pia Quinn Rosa
Sami Tess Uma Vik Wren Xavi Yara Zeke Abe Bea Cal Dora Eli Fern Gil Hugo Iris Joel Kai Lou Mae Ned
Ora Pete Rhea Sol Tara Ugo Val Wes""".split()
# (what the visitor says, the word that must appear when it is said, how to ask for it later)
DETAILS = [
    ("I brought a yellow kite with me today", "kite", "what I brought with me today"),
    ("I have a dog named Pepper at home", "pepper", "what my dog is called"),
    ("my favorite color is purple", "purple", "what my favorite color is"),
    ("I have four little sisters", "four", "how many sisters I have"),
    ("I lost my blue mitten this morning", "mitten", "what I lost this morning"),
    ("I am going to the mountains tomorrow", "mountains", "where I am going tomorrow"),
    ("I have a cat named Mango", "mango", "what my cat is called"),
    ("I play the trumpet in a band", "trumpet", "what I play in my band"),
    ("my birthday is on Sunday", "sunday", "which day my birthday is"),
    ("I brought a jar of shiny buttons", "buttons", "what was in the jar I brought"),
    ("I just learned to ride a bicycle", "bicycle", "what I just learned to ride"),
    ("I have seven marbles in my pocket", "seven", "how many marbles are in my pocket"),
    ("my grandmother knits red socks", "socks", "what my grandmother knits"),
    ("I found a white feather on the beach", "feather", "what I found on the beach"),
    ("I am building a tree house", "tree house", "what I am building"),
    ("I brought an orange umbrella", "umbrella", "what I brought with me"),
    ("my best friend is called Tobias", "tobias", "what my best friend is called"),
    ("I am scared of thunder", "thunder", "what I am scared of"),
    ("I keep a little green frog in a tank", "frog", "what I keep in a tank"),
    ("I baked lemon cookies this morning", "lemon", "what kind of cookies I baked"),
    ("my boat is called the Wobbly Duck", "wobbly duck", "what my boat is called"),
    ("I have a scar on my knee from falling off a swing", "swing", "how I got the scar on my knee"),
    ("I collect rocks with stripes", "stripes", "what kind of rocks I collect"),
    ("I am learning to whistle", "whistle", "what I am learning to do"),
]
CREATURE_DETAILS = [  # for visitors who are sea creatures themselves
    ("I lost one of my legs to a hungry fish last spring", "legs", "what I lost last spring"),
    ("I live under a sunken green bottle", "bottle", "where I live"),
    ("I have twelve brothers and sisters", "twelve", "how many brothers and sisters I have"),
    ("I found a shiny silver ring on the sand", "ring", "what I found on the sand"),
    ("my favorite snack is tiny pink shrimp", "shrimp", "what my favorite snack is"),
    ("I swam all the way from the cold north", "north", "where I swam from"),
    ("I am afraid of the big boat with the loud motor", "boat", "what I am afraid of"),
    ("I sleep inside an old boot", "boot", "where I sleep"),
]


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
            persona = TRAIN_PERSONAS[i % len(TRAIN_PERSONAS)]  # 40 each for 640
            name = r.choice(NAMES)
            creature = r.random() < 0.35
            partner = r.choice(CREATURE_USERS if creature else HUMAN_USERS)
            visitor = r.choice([v for v in VISITOR_NAMES if v != name])
            say, key, ask = r.choice(CREATURE_DETAILS if creature else DETAILS)
            n = r.choices([8, 9, 10, 11, 12], weights=[3, 3, 3, 2, 1])[0]
            first, second = sorted(r.sample(range(max(6, n - 3), n + 1), 2))  # 1-based exchanges
            recalls = [{"exchange": first, "fact": "name"}, {"exchange": second, "fact": "detail"}]
            if r.random() < 0.5:
                recalls = [{"exchange": first, "fact": "detail"}, {"exchange": second, "fact": "name"}]
            f.write(json.dumps({
                "id": FIRST_ID + i, "persona": persona, "name": name,
                "user_kind": "creature" if creature else "human", "partner": partner,
                "topic": r.choice(TOPICS), "thing": None, "exchanges": n,
                "visitor": visitor, "detail": {"say": say, "key": key, "ask": ask}, "recalls": recalls,
                "system": system_prompt(r, persona, name, partner)}) + "\n")
    print(f"{a.n} specs -> {path('specs.jsonl')}")


def exchange_task(spec, k):
    """What the visitor must do in exchange k (1-based), and how to check it."""
    v, d = spec["visitor"], spec["detail"]
    for rc in spec["recalls"]:
        if rc["exchange"] == k:
            if rc["fact"] == "name":
                return ("Ask " + spec["name"] + " if they still remember your name. Do NOT say your name.",
                        {"absent": [v.lower()], "cue": ["name", "called", "who i am"], "recall": "name"})
            return (f"Ask {spec['name']} if they remember {d['ask']}, "
                    f"which you told them near the start. Do NOT say the answer.",
                    {"absent": [d["key"]], "cue": cue_words(d["ask"]), "recall": "detail"})
    if k == 1:
        return (f"Say hello, tell {spec['name']} your name is {v}, and say one more short thing.",
                {"present": [v.lower()]})
    if k == 2:
        return (f"Answer what {spec['name']} said, then tell them this about yourself: {d['say']}.",
                {"present": [d["key"]]})
    later = [rc["exchange"] for rc in spec["recalls"] if rc["fact"] == "detail"][0]
    hide = [v.lower()] + ([d["key"]] if k < later else [])
    return (f"Keep chatting about {spec['topic']} or whatever {spec['name']} just said. "
            f"Do not say your name again" + (f" and do not mention {d['key']} again." if k < later else "."),
            {"absent": hide})


def reader_brief(spec):
    species = PERSONAS[spec["persona"]][0]
    who = spec["partner"]
    return (f"You are {spec['visitor']}, {who}, talking with {spec['name']}, {species}. "
            f"Write ONLY your next spoken line to {spec['name']}: one to three short sentences in plain "
            "everyday words that a child could read. No footnotes, no citations, no stage directions, "
            "no quotation marks, no lists. Answer what they just said.")


STOP = set("what how many which where who is was are am i my me in with of the a to do did you your "
           "kind day just have this on and from got best today last".split())


def cue_words(ask):
    """Content words of a recall question; the Reader's line must use one, so it asks the right thing."""
    return [w for w in re.findall(r"[a-z]+", ask.lower()) if w not in STOP]


SYNONYMS = {"afraid": ["scared", "scare", "fear", "frighten"], "scared": ["afraid", "scare", "fear", "frighten"],
            "learning": ["learn", "practic"], "brought": ["bring", "with me", "carry", "carrying"],
            "scar": ["mark"], "live": ["home", "living"], "sleep": ["bed", "sleeping"]}


def states_detail(line, detail):
    """The key word and at least one cue (or synonym) from the recall question appear."""
    low = line.lower()
    if not re.search(r"\b" + re.escape(detail["key"]), low):
        return False
    cues = cue_words(detail["ask"])
    cues += [x for c in cues for x in SYNONYMS.get(c, [])]
    return any(re.search(r"\b" + re.escape(w), low) for w in cues)


def check(line, rule):
    low = line.lower()
    if rule.get("cue") and not any(re.search(r"\b" + re.escape(w), low) for w in rule["cue"]):
        return "recall question does not ask about the fact"
    for w in rule.get("present", []):
        if not re.search(r"\b" + re.escape(w) + r"\b", low):
            return f"missing {w}"
    for w in rule.get("absent", []):
        if re.search(r"\b" + re.escape(w) + r"\b", low):
            return f"gave away {w}"
    return None


NAME_ASKS = ["{c}, do you remember my name?", "Do you still know who I am? What is my name?",
             "Can you remember what I am called?", "Here is a memory game, {c}. What is my name?",
             "Do you remember my name from when I said hello?", "I wonder if you remember. What did I say my name was?"]
DETAIL_ASKS = ["Do you remember {ask}?", "{c}, can you remember {ask}?",
               "Here is a memory game. Do you remember {ask}?", "Do you still know {ask}? I told you at the start.",
               "I told you something about me before. Do you remember {ask}?"]


def recall_line(spec, k):
    """Memory questions are templated: the Reader drifts off the fact it is told to ask about."""
    for rc in spec["recalls"]:
        if rc["exchange"] == k:
            r = random.Random(spec["id"] * 100 + k)
            t = r.choice(NAME_ASKS if rc["fact"] == "name" else DETAIL_ASKS)
            return t.format(c=spec["name"], ask=spec["detail"]["ask"])
    return None


class ReaderStuck(Exception):
    pass


def reader_line(spec, turns):
    import urllib.request
    k = len(turns) // 2 + 1
    templated = recall_line(spec, k)
    if templated:
        return templated, "template"
    task, rule = exchange_task(spec, k)
    msgs = [{"role": "system", "content": reader_brief(spec) + " This time: " + task}]
    if not turns:
        msgs.append({"role": "user", "content": f"({spec['name']} comes over to you.) Begin the conversation."})
    for t in turns:
        msgs.append({"role": "assistant", "content": t["content"]} if t["role"] == "user"
                    else {"role": "user", "content": f"{spec['name']}: {t['content']}"})
    if turns:
        msgs[-1]["content"] += f"\n\n(Your next line. {task})"
    last = None
    for attempt in range(16):
        body = {"model": dl.READER, "stream": False, "think": False, "messages": msgs,
                "options": {"temperature": min(1.1, 0.8 + 0.05 * attempt), "num_predict": 120, "seed": spec["id"] * 100 + k * 10 + attempt}}
        req = urllib.request.Request(dl.URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        raw = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
        line = dl.clean_reader(raw, spec["name"])
        last = dl.reader_ok(line, spec["name"]) or check(line, rule)
        if not last and re.search(r"^\s*" + re.escape(spec["name"]) + r"\s*:", line):
            last = "speaker label"
        if not last:
            if k == 2 and not states_detail(line, spec["detail"]):
                # The Reader mentioned the key word without stating the fact (thunder, but not
                # scared of it). Add the fact verbatim so the later recall is fair.
                say = spec["detail"]["say"]
                line = line.rstrip() + " " + say[0].upper() + say[1:] + "."
                return line, f"{attempt}+detail"
            return line, attempt
    raise ReaderStuck(last)


def creature_reject(text, spec, k):
    t = text.strip()
    words = t.split()
    if not 3 <= len(words) <= 50:
        return f"{len(words)} words; use 3 to 50"
    if "—" in t or "–" in t:
        return "no em or en dashes; use commas or periods"
    if "*" in t or re.search(r"\([^)]*\)", t):
        return "no stage directions"
    if re.search(r"\bAI\b|language model|assistant|chatbot", t, re.I):
        return "no AI talk"
    if ", ".join(PERSONAS[spec["persona"]][2].split(", ")[:2]) in t.lower():
        return "do not recite the trait list from the system prompt"
    if any(ord(c) > 0x2019 and c not in "…" for c in t):
        return "plain text only, no emoji or special symbols"
    low = t.lower()
    for rc in spec["recalls"]:
        # Between the introduction and the memory question, the fact stays unsaid, so the
        # answer has to come from far back rather than from the last few lines.
        intro = 1 if rc["fact"] == "name" else 2
        word = spec["visitor"].lower() if rc["fact"] == "name" else spec["detail"]["key"]
        if intro < k < rc["exchange"] and re.search(r"\b" + re.escape(word) + r"\b", low):
            return (f"do not say {word!r} yet; it is saved for a memory question later "
                    + ("(do not call the visitor by name)" if rc["fact"] == "name" else "(talk about something else)"))
    for rc in spec["recalls"]:
        if rc["exchange"] == k:
            want = spec["visitor"].lower() if rc["fact"] == "name" else spec["detail"]["key"]
            if not re.search(r"\b" + re.escape(want) + r"\b", t.lower()):
                return f"this is a memory question: the answer must say {want!r} (look back at the start)"
            if len(re.findall(r"\b" + re.escape(want) + r"\b", t.lower())) > 1:
                return f"say {want!r} only once in this answer"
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
    row["provenance"] = {"generator": VERSION, "user_turns": {"author": "reader", "model": dl.READER},
                         "assistant_turns": {"author": st.get("author", "claude")},
                         "visitor": spec["visitor"], "detail": spec["detail"], "recalls": spec["recalls"],
                         "templated_user_turns": [rc["exchange"] for rc in spec["recalls"]],
                         "reader_retries": st["retries"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(path("chat.jsonl"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    st["done"] = True
    save(st)


def show(spec, st):
    species, habitat, traits = PERSONAS[spec["persona"]]
    print(f"YOU ARE: {spec['name']}, {species}. Home: {habitat}. Personality: {traits}.")
    print(f"SYSTEM: {spec['system']}")
    k = len(st["turns"]) // 2 + 1
    print(f"EXCHANGE {k} of {spec['exchanges']}")
    for t in st["turns"]:
        print(("VISITOR: " if t["role"] == "user" else f"{spec['name'].upper()}: ") + t["content"])
    for rc in spec["recalls"]:
        if rc["exchange"] == k:
            print("NOTE: the visitor is testing your memory. Answer from what they told you earlier.")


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
    show(spec, st)


def turn(a):
    spec = load_specs()[a.id]
    st = json.load(open(state_path(a.id)))
    if st["done"]:
        print("DONE (already finished)")
        return
    k = len(st["turns"]) // 2 + 1  # the exchange this reply completes
    why = creature_reject(a.text, spec, k)
    if why:
        print(f"REJECT {why}")
        return
    st["turns"].append({"role": "assistant", "content": a.text.strip()})
    if len(st["turns"]) // 2 >= spec["exchanges"]:
        finish(st, spec)
        print("DONE")
        return
    try:
        line, tries = reader_line(spec, st["turns"])
    except ReaderStuck as e:
        # Usually the reply invites the visitor to repeat a fact saved for a memory question.
        print(f"REJECT the visitor could not answer without repeating something saved for later ({e}). "
              "Rewrite your reply so it moves to a new subject and asks about something else.")
        return
    st["turns"].append({"role": "user", "content": line})
    st["retries"].append(tries)
    save(st)
    k = len(st["turns"]) // 2 + 1
    memo = any(rc["exchange"] == k for rc in spec["recalls"])
    print(f"VISITOR ({k} of {spec['exchanges']}){' [MEMORY QUESTION]' if memo else ''}: {line}")


def ids(a):
    k, n = map(int, a.part.split("/"))
    print(" ".join(str(i) for i in sorted(load_specs())[k::n]))


def status(a):
    sp = load_specs()
    states = [json.load(open(state_path(i))) for i in sp if os.path.exists(state_path(i))]
    rows = sum(1 for _ in open(path("chat.jsonl"))) if os.path.exists(path("chat.jsonl")) else 0
    print(f"{len(sp)} specs, {len(states)} started, {sum(s['done'] for s in states)} done, {rows} rows in chat.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["specs", "ids", "start", "turn", "status"])
    ap.add_argument("--n", type=int, default=640)
    ap.add_argument("--seed", type=int, default=62)
    ap.add_argument("--id", type=int)
    ap.add_argument("--text")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--author", default="claude")
    a = ap.parse_args()
    {"specs": specs, "ids": ids, "start": start, "turn": turn, "status": status}[a.cmd](a)
