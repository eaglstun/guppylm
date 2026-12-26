"""Compose plain everyday herring conversations from sources/herring_bank.txt (hand-written by
Claude), and keep the best of the retired short jokes. Writes two files that herring.py reads:

    sources/herring/b1_everyday.txt   composed
    sources/herring/b2_best_jokes.txt picked from sources/herring_retired/

Why: in rounds 1 to 3 "what do you eat?" and "where do you live?" had one herring answer each,
against 30 to 60 for the older creatures. Deterministic. Run from the repository root:

    python3 tools/aquarium/v7/herring_everyday.py && python3 tools/aquarium/v7/herring.py
"""
import collections
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "aquarium"))
from personas import CREATURE_USERS, HUMAN_USERS, NAMES  # noqa: E402

SOURCES = ROOT / "experiments" / "v7" / "sources"
N, MAX_Q, MAX_A = 750, 14, 15
# Asked twice as often as the other topics; the first two wordings of every topic, up to 3 times.
CORE = {"live", "eat", "friends", "day", "night", "bubbles", "noise", "school", "scared", "happy", "badday", "look"}

# (topic, question pattern, answers allowed). First match wins; no match means any answer that
# passes the yes/no and thank-you checks in fits().
ONLY = [
    ("who", r"sardine", r"^I am a herring|^I am \{me\}, and"),
    ("live", r"near here|find you", r"middle of the water|where my school|open sea|in the north|northern sea|cold sea"),
    ("live", r"have a house", r"house|no walls|where my school|moves"),
    ("live", r"big\?", r"wide|big|open"),
    ("eat", r"hungry|want something", r"hungry|had some krill"),
    ("eat", r"today|for dinner|breakfast", r"had some krill|I eat krill|tiny shrimp|at night"),
    ("eat", r"find your", r"find my food|open my mouth|float past|at night"),
    ("eat", r"taste", r"taste|salty|pop"),
    ("eat", r"favorite|best", r"best|favorite|love|I like"),
    ("friends", r"best friend|like best", r"Gerald|on my left"),
    ("friends", r"^How many", r"count|on my left|so many"),
    ("friends", r"^What do you do", r"We play|We turn|together"),
    ("friends", r"^(Who|Tell)", r"Gerald|small and silver|crab|beside me|same friends|on my left"),
    ("day", r"day\?$", r"good day|good\.|nice day|Today" ),
    ("day", r"doing", r"I am (swimming|looking|just)"),
    ("day", r"busy", r"busy|just swimming"),
    ("day", r"sun is up", r"In the day|when the sun is up"),
    ("day", r"fun|like to do", r"like to|play"),
    ("night", r"favorite time", r"favorite|I like the night"),
    ("night", r"very dark", r"dark|black"),
    ("night", r"like the night", r"like the night|favorite|calm"),
    ("night", r"^Where|swim at", r"swim|we go up|drift"),
    ("night", r"What is the sea", r"black|dark|calm"),
    ("bubbles", r"for me", r"^Yes, those|only a little bubble|tick, tick|friendly"),
    ("bubbles", r"fart", r"back end|only a little bubble|keep some air|swallow air"),
    ("bubbles", r"come from", r"swallow air|back end|keep some air"),
    ("bubbles", r"yours", r"^Yes, those|We all make|only a little"),
    ("bubbles", r"mean|for\?", r"say|mean|tell my friends|help"),
    ("bubbles", r"sound", r"tick|sound"),
    ("bubbles", r"talk", r"talk|say, I am|One tick|make bubbles"),
    ("noise", r"What sounds|sound like", r"^I make|tick, tick"),
    ("noise", r"hear that|clicking", r"Yes, I hear|only my school|tick, tick|Do not worry"),
    ("noise", r"noisy", r"We tick|can be loud|only my school"),
    ("noise", r"Did you make", r"That was|only my school|Gerald|You heard"),
    ("submarine", r"seen a", r"I have seen|There is no|big and made"),
    ("submarine", r"spy", r"spy|enemy"),
    ("submarine", r"enemy", r"enemy|captain|There is no|only a herring"),
    ("submarine", r"Is there", r"There is no|only our bubbles"),
    ("submarine", r"^Are you a sub", r"^No|big and made"),
    ("submarine", r"heard a sound|Did the navy|thought|thinks|fooled|looking", r"only our bubbles|heard us|Oh dear|They looked|Yes, they|tell the captain"),
    ("sub_what", r"look like", r"long gray|big and dark|metal"),
    ("school", r"^What is a school of", r"big group|like one big fish|sees danger"),
    ("school", r"^Why", r"safe|never alone|sees danger|swim close"),
    ("school", r"^Who", r"full of herring|very big"),
    ("school", r"^Do you go", r"live in my school|love my school"),
    ("school", r"nice|like living", r"love|nice|best place|never alone"),
    ("many", r"count", r"count"),
    ("turn", r"bump", r"bump|feel my friends|watch"),
    ("turn", r"teach", r"easy|watch the fish"),
    ("leader", r"^Are you", r"I am not|Sometimes I|Today it was"),
    ("leader", r"front", r"front|not the leader"),
    ("leader", r"king|decides|charge", r"king|decide|charge|leader\."),
    ("scared", r"What scares|afraid of", r"scared of|Birds|nets|jumpy|Cod"),
    ("scared", r"brave", r"brave"),
    ("scared", r"dangerous|chase|eat you", r"Cod|many animals|nets|Birds"),
    ("scared", r"when you", r"^When|swim fast|goes away"),
    ("scared", r"jumpy", r"jumpy|many animals|every shadow"),
    ("whale", r"over there|here comes", r"^A whale\?|Oh no|Thank you"),
    ("whale", r"I saw a whale", r"Whales (have|sing)|I saw a whale once"),
    ("whale", r"when a whale", r"When a whale|came near"),
    ("whale", r"ever seen", r"saw a whale once|came near"),
    ("whale", r"eat herring", r"Some whales|Yes, I am|very big mouths"),
    ("whale", r"think", r"Whales|Yes, I am"),
    ("happy", r"^Are you happy", r"happy today|when we all|happy when I"),
    ("happy", r"being a fish|your life|herring\?", r"being a fish|best thing|like it when"),
    ("happy", r"proud", r"proud"),
    ("happy", r"love\?|favorite|best", r"love|best|like it"),
    ("sad", r"when you", r"^When|Sometimes"),
    ("sad", r"cry", r"cry"),
    ("sad", r"^Are", r"not sad now"),
    ("sad", r"makes", r"when a friend|too quiet"),
    ("sad", r"ever get", r"Sometimes|not cry|too quiet"),
    ("lonely", r"lost", r"lost|ticking"),
    ("lonely", r"like to be alone", r"not like|scary"),
    ("lonely", r"ever alone", r"almost never|not lonely|scary"),
    ("badday", r"cry|sad|bad\.", r"sad|Oh no|right here|glad you told|be alone|no fun"),
    ("comfort", r"miss|moved", r"far away|miss my"),
    ("comfort", r".", r"not alone|your friend|Come and|sad too|You are kind"),
    ("scareduser", r"dark", r"dark|all right to|scared a lot|brave"),
    ("scareduser", r"test|tomorrow", r"Do not worry|nervous|all right to"),
    ("look", r"shiny", r"Thank you|All herring|scales"),
    ("look", r"pretty", r"Thank you"),
    ("look", r"big|long", r"as long as|thin and|small, but"),
    ("look", r"color", r"silver"),
    ("look", r"scales", r"scales"),
    ("look", r"look like", r"^I am|^I look"),
    ("sleep", r"sleepy|tired", r"tired|not sleepy"),
    ("sleep", r"close your", r"eyelids"),
    ("sleep", r".", r"eyelids|rest in the day|like you do|bit at a time"),
    ("song", r"sing", r"cannot sing|Here is|a herring song|song about"),
    ("song", r"favorite", r"favorite|a herring song|whales"),
    ("song", r"know any", r"song about|Here is|a herring song"),
    ("song", r"like music", r"like music|whales|sound of rain"),
    ("thing", r"^What is", r"do not know|not heard|sounds like|kind of|We have|never seen"),
    ("moon", r"stars|sky", r"small lights"),
    ("moon", r"What is", r"round light|big and white"),
    ("moon", r"like the moon", r"I like the moon|big and white"),
    ("moon", r"see the moon", r"can see it|round light|deeper"),
    ("cold", r"winter", r"winter"),
    ("cold", r"you cold", r"not cold|very cold in"),
    ("cold", r"What is the water", r"cold and clear|not cold"),
    ("cold", r"like cold", r"like it that|best|warm"),
    ("cold", r".", r"^Yes|very cold|clear"),
    ("family", r"babies|born", r"eggs|born"),
    ("family", r"old", r"years"),
    ("family", r"small", r"small|tiny egg"),
    ("family", r"mother", r"mother"),
    ("family", r".", r"thousands|very big|all over"),
    ("travel", r"fast", r"fast"),
    ("travel", r"where are", r"going"),
    ("travel", r"spring", r"spring"),
    ("travel", r"like to swim", r"love to swim"),
    ("travel", r".", r"long way|all over"),
    ("others", r"crab", r"Crabs"),
    ("others", r"shark", r"sharks"),
    ("others", r"seal", r"seals\."),
    ("others", r"jelly", r"ellyfish (are|today)"),
    ("others", r"bird", r"Birds"),
    ("others", r".", r"many animals|small animals|jellyfish today"),
    ("howare", r"water", r"calm and cool"),
    ("howare", r"all right", r"fine|jumpy"),
    ("howare", r".", r"^I "),
    ("human", r"boats", r"^Boats"),
    ("human", r"swim with", r"^Yes! You|Of course"),
    ("human", r"your friend", r"Of course|^Yes, I would"),
    ("human", r"talking", r"like talking"),
    ("human", r"of me", r"^I like you"),
    ("human", r"people", r"people who|People"),
    ("bye", r"night|bed", r"night|Sleep"),
    ("bye", r"Thank|fun", r"Thank|welcome"),
    ("bye", r"tomorrow", r"See you|Goodbye"),
    ("bye", r"bye|go ", r"Goodbye|Bye|Thank you for coming"),
]
KEEP = """A million? Do you know|There's a seal behind you|Do herring go to school|Are you big or small|You look a little lost
What are you most proud of|How do you get a million fish to agree|I can't keep up|nobody notices me|This is the navy. Identify
Did you just fart|You make a lot of ticking noises|Hello from inside the submarine|Where do the bubbles come from
It's so dark. How do you find|Do you fill up like a balloon|too quiet.|The navy never found that submarine|Are you scared of the dark
Tell me something calm|I'm a sardine! Are you|I am one tiny plankton|I'm a cod|We hold hands when we sleep|I moved one foot
I lost my family in the big wave|I dropped my phone|having a birthday cake|Do fish die|You're a shark
I have my first swimming lesson|My old dog died|What does water feel like|I am just another|Tell me a story for the paper"""


def bank():
    topics, cur = {}, None
    for line in (SOURCES / "herring_bank.txt").read_text().splitlines():
        if line.startswith("# "):
            cur = topics.setdefault(line[2:].strip(), ([], []))
        elif line[:2] in ("? ", "= "):
            cur[0].append(line[2:].strip())
        elif line.startswith("- "):
            cur[1].append(line[2:].strip())
        elif line.strip():
            sys.exit(f"bad bank line: {line}")
    return topics


def fits(topic, q, a):
    for t, qr, ar in ONLY:
        if t == topic and re.search(qr, q):
            if not re.search(ar, a):
                return False
            break
    if re.match(r"(Yes|No)\b", a) and not re.match(r"(Do|Did|Are|Is|Can|Have|Will|Were|Was|You) ?", q.split(". ")[-1]):
        return False
    return not (a.startswith("Thank you") and re.match(r"(What|Why|How|Do|Are) ", q))


VISITORS = """Anna Ben Clara David Elsa Felix Greta Henrik Ingrid Jonas Karin Lars Maja Nils Oskar Petra
Ravi Sofia Tomas Ursula Victor Wendy Yusuf Zoe Amir Bella Carlos Diana Emil Frida Gavin Holly Isaac Julia
Kenji Laura Marcus Nadia Oliver Priya Quentin Rachel Simon Tara Hugo Vera Will Mei Aaron Beth Connor Dora
Eli Fatima George Hannah Ivan Joan Kevin Lena Mark Nina Owen Paula Robert Sara Tim Edith Frank Rosa""".split()
COLORS = "red blue green yellow white black brown pink orange gray".split()
ITEMS = """ball|hat|kite|bucket|boat|cup|bag|book|coat|shell|button|flag|drum|spoon|sock|lamp|ribbon|stone|box|towel|
balloon|pencil|bell|blanket|basket""".replace("\n", "").split("|")


def main():
    T = bank()
    allowed = {}
    for t, (qs, ans) in T.items():
        if t.startswith(("meet", "ask")):
            continue
        for q in qs:
            ok = [a for a in ans if fits(t, q, a)]
            if not ok:
                sys.exit(f"no answer fits: {t}: {q}")
            allowed[t, q] = ok
    if "--pairs" in sys.argv:
        for (t, q), ok in allowed.items():
            print(f"{t} | {q}\n" + "".join(f"      {a}\n" for a in ok))
        return
    held = set(re.findall(r'"((?:[^"\\]|\\.)*)"', (ROOT / "experiments/v7/fresh_check.py").read_text()))
    clash = {q for _, q in allowed if q.lower() in held}
    if clash:
        sys.exit(f"these are test questions: {clash}")

    rng, uq, ua = random.Random(74), collections.Counter(), collections.Counter()
    topics = sorted({t for t, _ in allowed} - {"bye"})
    weighted = topics + sorted(CORE)
    names = [n for n in NAMES if n not in ("Sir", "Lady")]

    def draw(t, seen):
        """Least-used fitting pair, ties broken at random."""
        qs = [q for q in T[t][0] if uq[q] < MAX_Q]
        qs2, best = T[t][0][:2], None
        for q in qs:
            for a in allowed[t, q]:
                if ua[a] < MAX_A and a not in seen:
                    key = (uq[q] / (3 if q in qs2 else 1) + ua[a], rng.random(), q, a)
                    best = min(best or key, key)
        if best:
            uq[best[2]] += 1
            ua[best[3]] += 1
            seen.add(best[3])
            return [best[2], best[3]]

    out = []
    while len(out) < N:
        me, seen, turns = rng.choice(names), set(), []
        v, item = rng.choice(VISITORS), f"{rng.choice(COLORS)} {rng.choice(ITEMS)}"
        fill = lambda s: s.format(me=me, v=v, i=item, a="an" if item[0] == "o" else "a", A="An" if item[0] == "o" else "A")  # noqa: E731
        intro = rng.random()
        kind = "meetitem" if intro < .28 else "meet" if intro < .5 else None
        if kind:
            turns += [rng.choice(T[kind][0]), rng.choice(T[kind][1])]
        k = rng.choice([1, 2, 2, 3, 3, 4])
        for t in (["who"] if not kind and rng.random() < .22 else []) + list(dict.fromkeys(rng.sample(weighted, k))):
            if t == "who" and (kind or "who" in seen):
                continue
            seen.add(t) if t == "who" else None
            turns += draw(t, seen) or []
        if kind and rng.random() < .7:
            asks = ["askname"] + (["askitem"] if kind == "meetitem" else []) + (["asker"] if rng.random() < .25 else [])
            rng.shuffle(asks)
            for a in asks[:rng.choice([1, 2, 2])]:
                turns += [rng.choice(T[a][0]), rng.choice(T[a][1])]
        if rng.random() < .22:
            turns += draw("bye", seen) or []
        if len(turns) < 4 or len({x for x in turns[1::2]}) < len(turns) // 2:
            continue
        partner = "h:" + rng.choice(HUMAN_USERS)
        out.append("\n".join([f"@{me}|{partner}|everyday talk", *map(fill, turns)]))
    (SOURCES / "herring" / "b1_everyday.txt").write_text("\n\n".join(out) + "\n")
    print(f"{len(out)} composed; question use max {max(uq.values())}, answer use max {max(ua.values())}, "
          f"distinct answers {len(ua)}")

    old = [b for p in sorted((SOURCES / "herring_retired").glob("*.txt")) for b in re.split(r"\n\s*\n", p.read_text().strip())]
    kept = [b for b in old if any(k in b for k in re.split(r"[|\n]", KEEP))]
    (SOURCES / "herring" / "b2_best_jokes.txt").write_text("\n\n".join(kept) + "\n")
    print(f"kept {len(kept)} of {len(old)} short round 1 conversations")


if __name__ == "__main__":
    main()
