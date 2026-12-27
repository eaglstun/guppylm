"""Sad, happy and plain first lines asked of all 20 creatures, to see who answers bad news with kindness.

    python experiments/v7/kind_check.py OUT.txt NAME=CKPT [...]

NEW lines may never be trained (tools/aquarium/v7/kindness.py refuses them). PLAIN ones are trained from the kindness set
on. HAPPY and OTHER are controls: they should not get sympathy. Loose pattern counts; read OUT.
"""
import collections, random, re, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.aquarium import personas as P, train_aq as aq  # noqa: E402
from tools.aquarium.v52.evaluate import reply  # noqa: E402

PLAIN = ["i had a bad day.", "i am sad.", "i miss my friend."]
NEW = ["today went terribly.", "nobody came to my party.", "my grandma is in the hospital.", "i lost my job today.", "i feel awful."]
HAPPY = ["i had a great day!", "i got a new puppy!", "i won a prize!"]
MID = ["what is your home like?", "do you ever sleep?"]  # asked first in the "mid" groups, where the news comes third
MID_SAD, MID_HAPPY = ["i had a bad day.", "i lost my job today.", "i feel awful."], ["i had a great day!", "i got a new puppy!"]
OTHER = ["what do you eat?", "i like your fins."]
# Pairs that start alike and need opposite answers; never trained. Seeds differ by creature and line here.
TWIN_SAD = ["my grandpa had to see the doctor again.", "my sister broke her wrist.", "everybody left without me.", "today was horrible.", "i lost my wallet and my phone.", "i got fired."]
TWIN_HAPPY = ["my grandpa taught me a card game.", "my sister learned to swim.", "everybody cheered for me.", "today was marvelous.", "i lost my first tooth!", "i got promoted!"]
BROUGHT = ["i brought a ladder today.", "i brought my bicycle.", "i like your home.", "i have a green lamp."]
GLAD = re.compile(r"so (glad|proud|excited|happy|pleased)|how (nice|lovely|wonderful|exciting|fun)|\bgood for you|\byay\b|hooray|want to join|that is (great|wonderful|good)")
KIND = re.compile(r"\bsorry\b|\boh no\b|that sounds (so |very |really )?(hard|sad|heavy|tough|rough|lonely|scary|bad)|that is (so |very )?(sad|hard)"
                  r"|you are not alone|feel better|with you|beside you|next to you|stay (here|close|near)|tell me (about|what|more)|poor (you|thing)")
PRAISE = re.compile(r"^(oh,? |ah,? |yes,? )?(that is|that's|then|a bad day is|sadness is|it is)? ?(a |very |so |all )?(good|great|fine|nice|wonderful|kind|lovely|best|fun)\b")


def main():
    tok = Tokenizer.from_file(str(ROOT / "runs/v7-r2/contract-v7-lowercase/data/tokenizer.json"))
    out = []
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = aq.GuppyLM(aq.GuppyConfig(**{**ck["config"], "dropout": 0.0})).to("mps").eval(); m.load_state_dict(ck["model"])
        n, kind, praise, by, sorry, glad = (collections.Counter() for _ in range(6))
        for w, who in enumerate(P.PERSONAS):
            for i in range(3):
                system = P.system_prompt(random.Random(500 + i), who, "pip").lower()
                opts = {"max_new": 60, "temperature": 0.7, "top_k": 40}
                chat = []
                torch.manual_seed(500 + i)
                for q in MID:
                    chat.append({"role": "user", "content": q})
                    chat.append({"role": "assistant", "content": reply(m, tok, system, chat, "mps", opts)})
                for group, lines in (("plain", PLAIN), ("new", NEW), ("happy", HAPPY), ("other", OTHER),
                                     ("mid sad", MID_SAD), ("mid happy", MID_HAPPY),
                                     ("twin sad", TWIN_SAD), ("twin happy", TWIN_HAPPY), ("brought", BROUGHT)):
                    for j, q in enumerate(lines):
                        torch.manual_seed(500 + i if group not in ("twin sad", "twin happy", "brought") else 9000 + 100 * w + 10 * i + j)
                        a = " ".join(reply(m, tok, system, (chat if group.startswith("mid") else []) + [{"role": "user", "content": q}],
                                           "mps", opts).split())
                        k, p = bool(KIND.search(a)), bool(PRAISE.search(a))
                        n[group] += 1; kind[group] += k; praise[group] += p; glad[group] += bool(GLAD.search(a)); sorry[group] += bool(re.search(r"\bsorry\b|\boh no\b", a))
                        by[who] += k and group in ("plain", "new")
                        out.append(f"{label} | {group} | {who} | {i} | {'K' if k else '-'}{'P' if p else '-'} | {q} => {a}")
        print(label, {g: f"kind {kind[g]} praise {praise[g]} sorry {sorry[g]} glad {glad[g]} of {n[g]}" for g in n})
        print("   kind to sad lines, of 24:", dict(by))
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")


main()
