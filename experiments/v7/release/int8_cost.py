"""Masked assistant-token loss on the v6 development split (unchanged in v7): float step-2000.pt vs its int8 rounding."""
import json, torch, torch.nn.functional as F
from tokenizers import Tokenizer
from tools.aquarium import train_aq as aq
torch.set_num_threads(8)
dev = json.load(open('runs/v7-k3/contract-v7-lowercase/development.json'))
rows = dev['rows'] if isinstance(dev, dict) and 'rows' in dev else dev
tok = Tokenizer.from_file('web/model/tokenizer.json')
def model_from(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = aq.GuppyLM(aq.GuppyConfig(**ck['config'])); m.load_state_dict(ck['model']); return m.eval()
out = {}
for name, path in (('float', 'runs/v7-k3/chat/model/step-2000.pt'), ('int8', 'runs/v7-release/int8.pt')):
    m = model_from(path); tot = n = 0
    with torch.no_grad():
        for r in rows:
            x, y = aq.encode_chat(tok, r, 1024)
            logits = m(torch.tensor([x]))[0][0]
            y = torch.tensor(y); keep = y > 0
            tot += F.cross_entropy(logits[keep], y[keep], reduction='sum').item(); n += int(keep.sum())
    out[name] = tot / n; print(name, len(rows), 'rows', n, 'tokens', round(out[name], 4))
print('int8 cost', round(out['int8'] - out['float'], 4))
