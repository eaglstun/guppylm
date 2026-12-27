"""Greedy parity: PyTorch chat.py vs the gpt2 GGUF under Ollama.

    python ollama_parity.py HF_DIR OLLAMA_MODEL

Sends the same prompt through both (Ollama raw mode, temperature 0) and compares replies.
"""
import json, sys, urllib.request, importlib.util, torch

hf, model = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("chat", f"{hf}/chat.py")
chat = importlib.util.module_from_spec(spec); spec.loader.exec_module(chat)
m, tok, P = chat.load(hf)

NAMES = {"guppy": "Pebble", "octopus": "Juniper", "dolphin": "Echo", "narwhal": "Quilliam",
         "betta": "Duchess", "manatee": "Bartholomew", "blue_whale": "Sprinkles", "hermit_crab": "Marbleton", "herring": "Gerald"}
CASES = [
    ("guppy", ["what's hiding behind your castle, pebble?"]),
    ("octopus", ["hi juniper! what are you reading?"]),
    ("dolphin", ["hello echo", "my name is sam and i like trains", "what is my name?"]),
    ("narwhal", ["do you like your mirror?"]),
    ("betta", ["you're a very pretty fish"]),
    ("blue_whale", ["how big is the ocean?"]),
    ("hermit_crab", ["are you moving into a new shell?"]),
    ("herring", ["why do you talk in bubbles, gerald?", "i had a bad day."]),
    ("manatee", ["i had a bad day."]),
]

def ollama(prompt):
    body = json.dumps({"model": model, "prompt": prompt, "raw": True, "stream": False,
                       "options": {"temperature": 0, "num_predict": 80, "seed": 0}}).encode()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", body,
                               {"Content-Type": "application/json"}))
    return json.load(r)["response"]

ok = 0
for creature, users in CASES:
    p = P["personas"][creature]
    system = P["template"].format(name=NAMES[creature], species=p["species"], habitat=p["habitat"], traits=p["traits"]).lower()
    turns = []
    for u in users:
        turns.append({"role": "user", "content": u})
        ref = chat.reply(m, tok, system, turns, temperature=0)
        text = f"<|im_start|>system\n{system}<|im_end|>\n" + "".join(
            f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n" for t in turns) + "<|im_start|>assistant\n"
        assert tok.encode(text).ids == chat.prompt_ids(tok, system, turns), "tokenization differs"
        got = ollama(text)
        same = got.strip() == ref.strip()
        ok += same
        print(f"{'SAME' if same else 'DIFF'} [{creature}] {u}\n  torch : {ref}\n  ollama: {got}")
        turns.append({"role": "assistant", "content": ref})
n = sum(len(u) for _, u in CASES)
print(f"\n{ok}/{n} greedy replies identical")
