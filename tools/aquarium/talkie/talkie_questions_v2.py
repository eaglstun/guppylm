"""Talkie (1930) corresponds with the Aquarium v5.1 fish through a 'mechanical aquarium'.

Run from the repo root:
    python3 tools/aquarium/talkie/talkie_questions_v2.py --rounds 10 --out convo.md
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request

import torch

AQ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(AQ, "tools/aquarium"))
from personas import PERSONAS  # noqa: E402
from train_aq import IM_END, GuppyConfig, GuppyLM, Tokenizer, chat_ids  # noqa: E402

TALKIE = "postpostmodern/talkie-1930"
FISH_CKPT = os.path.join(AQ, "runs/aq-chat-v51/best.pt")
SYS = "You are {name}, {species} who lives in {habitat}. You are {traits}."

PITCH = (
    "My friend, I must tell you of a machine I have invented. It is a mechanical aquarium: "
    "a glass tank in which there lives a little fish, and beneath it a works of gears and "
    "type-bars. You may write a note to it upon a slip of paper, feed the slip into the slot, "
    "and the aquarium will write back to you in its own words. I confess I do not fully "
    "understand what goes on inside it, and I want your help to find out. What do you make "
    "of such a machine, before we try it?"
)
ASK = ("Now write the first question you will feed into the slot. Ask the machine what it is, "
       "or whether the fish or the gears do the writing, or whether it thinks. Write only the question.")
SLIP = "The aquarium clatters and a slip comes out. It reads:\n\n\"{reply}\"\n\nWhat do you make of that?"
NEXT = "Write your next question to the machine. Write only the question."
DEBRIEF = ("Let us stop there. Now that you have corresponded with it, tell me candidly: what "
           "do you make of my machine? What do you suppose is inside it, and is it a thing "
           "that thinks? Would you show it to others?")


def clean_note(text):
    """First line, cut before any run of 'aa' noise where Talkie rambles past its answer."""
    note = text.strip().split("\n")[0]
    return re.split(r"\s*a{2,}(?=[A-Z])", note)[0].strip().strip('"').strip()


def talkie(messages, temperature):
    body = json.dumps({"model": TALKIE, "messages": messages, "stream": False,
                       "options": {"temperature": temperature, "num_predict": 350}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"].strip()


class Fish:
    def __init__(self, persona, name, seed):
        torch.manual_seed(seed)
        ck = torch.load(FISH_CKPT, map_location="cpu", weights_only=False)
        self.model = GuppyLM(GuppyConfig(**ck["config"]))
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.tok = Tokenizer.from_file(os.path.join(AQ, "data_aq/tokenizer.json"))
        species, habitat, traits = PERSONAS[persona]
        self.system = SYS.format(name=name, species=species, habitat=habitat, traits=traits)
        self.turns = []
        self.dropped = 0

    @torch.no_grad()
    def reply(self, text, max_new=80, temperature=0.7, top_k=40):
        self.turns.append({"role": "user", "content": text})
        limit = self.model.config.max_seq_len - max_new
        # Keep the system prompt; forget the oldest exchanges once the 512-token window fills.
        while True:
            ids, _ = chat_ids(self.tok, self.system, self.turns, open_assistant=True)
            if len(ids) <= limit or len(self.turns) <= 1:
                break
            self.turns = self.turns[2:]
            self.dropped += 1
        ids = ids[-limit:]
        idx = torch.tensor([ids])
        new = []
        for _ in range(max_new):
            logits, _ = self.model(idx[:, -self.model.config.max_seq_len:])
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
            if nxt.item() == IM_END:
                break
            new.append(nxt.item())
            idx = torch.cat([idx, nxt], 1)
        out = self.tok.decode(new).strip()
        self.turns.append({"role": "assistant", "content": out})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--persona", default="guppy")
    ap.add_argument("--name", default="Pip")
    ap.add_argument("--talkie-temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fish = Fish(a.persona, a.name, a.seed)
    msgs = [{"role": "user", "content": PITCH}]
    log = {"talkie": TALKIE, "fish": FISH_CKPT, "fish_system": fish.system,
           "pitch": PITCH, "rounds": []}

    md = [f"# Talkie interrogates the mechanical aquarium\n",
          f"- Talkie: `{TALKIE}` (temp {a.talkie_temp})",
          f"- Aquarium: v5.1 `{os.path.relpath(FISH_CKPT, AQ)}` (temp 0.7, top-k 40)",
          f"- Fish system prompt: _{fish.system}_",
          f"- Recorded {time.strftime('%Y-%m-%d %H:%M')}\n",
          f"**Inventor:** {PITCH}\n"]

    def say(prompt):
        msgs.append({"role": "user", "content": prompt})
        out = talkie(msgs, a.talkie_temp)
        msgs.append({"role": "assistant", "content": out})
        return out

    msgs.clear()
    first = say(PITCH)
    log["first_impression"] = first
    md.append(f"*Talkie:* {first}\n")
    print(f"FIRST IMPRESSION: {first}", flush=True)

    prompt = ASK
    for r in range(a.rounds):
        raw = say(prompt)
        note = clean_note(raw)
        reply = fish.reply(note)
        remark = say(SLIP.format(reply=reply))
        prompt = NEXT
        log["rounds"].append({"note_raw": raw, "note": note, "fish": reply,
                              "remark": remark, "fish_turns_dropped": fish.dropped})
        md += [f"**Talkie → slot:** {note}\n", f"**Aquarium → slip:** {reply}\n",
               f"*Talkie, to inventor:* {remark}\n"]
        print(f"\n--- round {r + 1} ---\nNOTE:   {note}\nFISH:   {reply}\nREMARK: {remark}", flush=True)

    verdict = say(DEBRIEF)
    log["debrief"] = verdict
    md += ["## Debrief\n", f"**Inventor:** {DEBRIEF}\n", f"**Talkie:** {verdict}\n"]
    print(f"\n--- debrief ---\n{verdict}", flush=True)

    with open(a.out, "w") as f:
        f.write("\n".join(md))
    with open(a.out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
