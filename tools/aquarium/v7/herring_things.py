"""Compose herring conversations about human objects, odd questions and feelings, from text that
Claude wrote by hand in sources/herring_{things,odd,care}.txt. Writes sources/herring/c1_things.txt.

Why: up to round 4 the herring had no rows about a human object; each original creature has
about 1,800. Deterministic. Run from the repository root (--pairs prints every pairing):

    python3 tools/aquarium/v7/herring_things.py && python3 tools/aquarium/v7/herring.py

herring_things.txt, per object: = visitor remark, - guess, * use, > visitor adds, < herring reacts.
"""
import collections
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "aquarium"))
from personas import HUMAN_USERS, NAMES  # noqa: E402
from tools.aquarium.v7.herring_everyday import COLORS, ITEMS, SOURCES, VISITORS, bank  # noqa: E402

N = 450
WHAT = ["What is {t}?", "Do you know what {t} is?", "What do you think {t} is?", "Have you ever seen {t}?", "Can you guess what {t} is?"]
USE = ["What would you do with {t}?", "If you had {t}, what would you do?", "What if I gave you {t}?"]
# Own wordings: the builder allows each visitor line 40 uses, and herring_bank.txt fills its own.
NAME_Q = ["Tell me, what am I called?", "So, who did you just meet?", "What was the name I told you?", "I bet you forgot who I am.",
          "Before I go, what is my name?", "Do you still know my name?", "Quick, what's my name?", "Which name did I give you?",
          "And who am I, little fish?", "What do my friends call me?"]
NAME_A = ["{v}. I kept it in a bubble, and I did not let it pop.", "You are {v}. I said it to myself while we talked.",
          "That is easy. You are {v}.", "{v}! A herring forgets many things, but not that.", "Your name is {v}, and it sounds nice in water.",
          "You are called {v}.", "It is {v}. I will know you next time by your shape and by your name.", "{v}, of course. You told me when you came.",
          "I know this one! You are {v}.", "Your name is {v}. It is the newest word I have."]
ITEM_Q = ["And what did I bring along?", "What was it that I had?", "Can you say what I am holding?", "What did I have when I came?",
          "What was my thing, again?", "Do you still know what I brought?"]
ITEM_A = ["It was {a} {i}. I looked at it from both sides.", "{A} {i}. I would know it anywhere.", "You have {a} {i}. I hope the tide does not take it.",
          "{A} {i}, and it was a good one.", "You came with {a} {i}. I told Gerald.", "That is easy. It is {a} {i}."]
BYE_Q = ["Good night, herring.", "I must go home now.", "It is late. Good night!", "I should go to bed.", "My bus is here. Goodbye!", "That was fun. See you soon!"]
BYE_A = ["Good night! Listen for the ticking. That is all of us, saying it too.", "Good night, friend. I will leave the moon on for you.",
         "Sleep well. I will look at the stars for both of us.", "All right. Come back when the light is low. That is the best time.",
         "Go safely, friend. I will keep a place for you on my left.", "Until next time! I will wave with my whole school.",
         "Oh, already? Then take this bubble with you.", "Swim home slowly, and look up on the way."]
# Things nobody can hand over get their own question instead of USE.
USE_FOR = {t: q for q, ts in {
    "What would you do at {t}?": "a wedding|a meeting|a museum|a birthday party",
    "What would you do if you met {t}?": "a teacher|a doctor|a snowman|a baby|a cat|a dog|a robot",
    "What would you do near {t}?": "a bridge|a lighthouse|a tree|a train|an airplane|a boat|an anchor",
    "What would you do if you had {t}?": "a job|a garden|homework",
    "What would you do with {t}?": "the internet",
    "Would you like {t}?": "a haircut",
}.items() for t in ts.split("|")}
# A guess that answers a remark, not a plain "what is it?".
REMARK = r"Happy birthday|For me|miss it|Hello!|you are all right|do for somebody|Poor thing|How many are you|makes you|scared\?|left some|How brave|holding on|hear the night|Somebody must like|no eyes|All of it|all of it|do you see on|Can you leave|stay so still|went by|gets tired|Are they all right|Does it still|like it already|Yours|all in a row|Did you|this in|hear it too"
PLAIN = r"I think (it|an?|the|this|bread) |^\S.*\? Is (it|this) |^Is it |^An? [a-z ]+ sounds|^I (hear|do not)"
# (question pattern, answers allowed) where a block's answers do not all fit its questions.
ONLY = [
    (r"^What is a dream", r"NONE"), (r"^What is time", r"^Time is|only know now"), (r"^What time", r"almost dark|only know now"),
    (r"^Do fish cry", r"NONE"), (r"^I have a secret", r"bit of a talker|Tell me softly"), (r"ghosts", r"sunken|big shadow"),
    (r"change about", r"^I would"), (r"world need", r"^It needs"), (r"^What makes you brave", r"scared all the time|alone"),
    (r"^How can I be brave", r"^Start|alone"), (r"perfect day", r"^The sea|^It begins"), (r"best day", r"^The sea|^It was"),
    (r"^How big is", r"so big|all my life"), (r"^Where does the sea", r"^It ends|all my life"), (r"ask a whale", r"^I would ask"),
    (r"met the queen", r"^I would say"), (r"tomorrow\.$", r"jumpy|a lot of the time|brave yet"), (r"^I am so scared", r"jumpy|a lot of|brave yet"),
    (r"^I lost the game", r"feels bad|same"), (r"^I got in trouble", r"feels bad|same"), (r"^What do you see right", r"^I see|^There|^I am"),
    (r"^If you had legs", r"beach|nearest hill"), (r"^I miss my grand", r"sorry|Tell me"),
]


def blocks(path):
    """Groups of questions followed by their answers."""
    out, last = [], "-"
    for line in path.read_text().splitlines():
        mark, text = line[0], line[2:].strip()
        if mark == "?" and last == "-":
            out.append(([], []))
        out[-1][0 if mark == "?" else 1].append(text)
        last = mark
    return out


def pairs(path):
    out = {}
    for qs, ans in blocks(path):
        for q in qs:
            rule = next((a for p, a in ONLY if re.search(p, q)), "")
            ok = [a for a in ans if re.search(rule, a)]
            if rule != "NONE" and not ok:
                sys.exit(f"no answer fits: {q}")
            if ok:
                out[q] = ok
    return out


def things():
    out = {}
    for block in re.split(r"^## ", (SOURCES / "herring_things.txt").read_text(), flags=re.M)[1:]:
        name, *lines = block.strip().splitlines()
        d = collections.defaultdict(list)
        for line in lines:
            d[line[0]].append(line[2:])
        d["plain"] = [a for a in d["-"] if re.search(PLAIN, a) and not re.search(REMARK, a)]
        out[name] = d
    return out


def main():
    T, odd, care, meet = things(), pairs(SOURCES / "herring_odd.txt"), pairs(SOURCES / "herring_care.txt"), bank()
    if "--pairs" in sys.argv:
        for t, d in T.items():
            print(t, "|", *("\n     " + a for a in d["plain"] or ["(remarks only)"]))
        for q, a in {**odd, **care}.items():
            print("?", q, *("\n     " + x for x in a))
        return
    held = "".join((ROOT / f"experiments/v7/{f}_check.py").read_text() for f in ("fresh", "unseen"))
    held = set(re.findall(r'"((?:[^"\\]|\\.)*)"', held))
    clash = [q for q in [*odd, *care, *(w.format(t=t) for w in WHAT + USE for t in T)] if q.lower() in held]
    if clash:
        sys.exit(f"these are test questions: {clash}")

    rng, used = random.Random(75), collections.Counter()
    names = [n for n in NAMES if n not in ("Sir", "Lady")]

    def least(options):
        """The least-used option, ties broken at random."""
        x = min(options, key=lambda o: (used[o], rng.random()))
        used[x] += 1
        return x

    def ask(table):
        q = least(list(table))
        return [q, least(table[q])]

    def about(name):
        d, r = T[name], rng.random()
        if r < .42 and d["plain"]:
            turns = [rng.choice(WHAT).format(t=name), least(d["plain"])]
        elif r < .84:
            turns = [d["="][0], least(d["-"])]
        else:
            return [USE_FOR.get(name, rng.choice(USE)).format(t=name), least(d["*"])]
        r = rng.random()
        if r < .5:
            turns += [d[">"][0], least(d["<"])]
        elif r < .75:
            turns += [USE_FOR.get(name, rng.choice(USE)).format(t=name), least(d["*"])]
        return turns

    out = []
    while len(out) < N:
        me, v, item = rng.choice(names), rng.choice(VISITORS), f"{rng.choice(COLORS)} {rng.choice(ITEMS)}"
        an = "an" if item[0] == "o" else "a"
        fill = lambda s: s.format(me=me, v=v, i=item, a=an, A=an.capitalize())  # noqa: E731
        r, turns, thing = rng.random(), [], None
        kind = "meetitem" if r < .15 else "meet" if r < .42 else None
        if kind:
            turns += [fill(rng.choice(meet[kind][k])) for k in (0, 1)]
        parts = []
        if rng.random() < .8:
            thing = least(list(T))
            parts.append(about(thing))
        if not parts or rng.random() < .55:
            parts.append(ask(odd))
        if rng.random() < .28:
            parts.append(ask(care))
        rng.shuffle(parts)
        turns += [x for p in parts for x in p]
        if kind and rng.random() < .7:
            for q, ans in [(NAME_Q, NAME_A)] + ([(ITEM_Q, ITEM_A)] if kind == "meetitem" else []):
                turns += [least(q), fill(least(ans))]
        if rng.random() < .15:
            turns += [least(BYE_Q), least(BYE_A)]
        if len(turns) < 4:
            continue
        head = f"@{me}|h:{rng.choice(HUMAN_USERS)}|{'odd things' if thing else 'wondering'}" + (f"|{thing}" if thing else "")
        out.append("\n".join([head, *turns]))
    (SOURCES / "herring" / "c1_things.txt").write_text("\n\n".join(out) + "\n")
    text = [x for o in out for x in o.splitlines()[2::2]]
    print(f"{len(out)} composed, {len(text)} exchanges, {len(set(text))} distinct replies; most used {used.most_common(3)}")
    for w in ("gerald", "moon", "herring", r"\btick", "i am a herring", "school", "left"):
        print(f"  {w}: {sum(bool(re.search(w, x.lower())) for x in text) / len(text):.0%}", end="")
    print()


if __name__ == "__main__":
    main()
