"""Is the herring a herring? Rows per creature, loss on herring rows, and sampled answers to
herring questions (v6 never saw a herring, so it is the baseline)."""
import collections, json, random, re, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P, train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

D = ROOT / "runs/v7/contract-v7-lowercase"
raw = json.loads((D / "train_A.json").read_text())
rows = raw if isinstance(raw, list) else next(v for v in raw.values() if isinstance(v, list))
species = {k: re.sub(r"^(a|an|the) ", "", v[0]) for k, v in P.PERSONAS.items()}
print("row keys:", list(rows[0]))
c = collections.Counter()
for r in rows:
    s = json.dumps(r).lower()
    c[str(r.get("persona") or r.get("fish") or next((k for k, n in species.items() if n in s[:500]), "?"))] += 1
print("rows per creature:", c.most_common())

QUESTIONS = ["who are you?", "what kind of fish are you?", "what was that ticking sound last night?", "why do you make bubbles at night?",
             "are you a submarine?", "what is it like in a school?", "how many of you are there?", "are you scared of whales?"]
GOOD = {"says pip": (0, r"\bpip\b"), "says herring": (1, r"\bherring"), "ticking: owns up / bubbles": (2, r"bubbl|that was (me|us)|it was (me|us)|\bwe (tick|talk)|tick"),
        "bubbles: talk/signal/school": (3, r"talk|\bsay|friend|school|together|each other|find|hello|close"), "submarine: denies / herring": (4, r"\bno\b|not a|herring|fish|bubbl"),
        "school: we/together/silver": (5, r"\bwe\b|together|silver|every|turn"), "many": (6, r"thousand|million|many|lots|count|hundred"), "whales": (7, r"yes|scare|whale|turn|school|hide|fast")}
tok = Tokenizer.from_file(str(D / "data/tokenizer.json"))
for a in sys.argv[1:]:
    label, path = a.split("=", 1)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to("mps").eval(); m.load_state_dict(ck["model"])
    hits, show = collections.Counter(), []
    N = 24
    for i in range(N):
        rng = random.Random(i); torch.manual_seed(i)
        system = P.system_prompt(rng, "herring", "pip").lower()
        for j, q in enumerate(QUESTIONS):
            r = reply(m, tok, system, [{"role": "user", "content": q}], "mps", {"max_new": 50, "temperature": 0.7, "top_k": 40})
            for k, (jj, rx) in GOOD.items():
                hits[k] += jj == j and bool(re.search(rx, r))
            if i < 5: show.append(f"  {q} => {r}")
    print(f"\n{label}, of {N}:", {k: hits[k] for k in GOOD}); print("\n".join(show))
