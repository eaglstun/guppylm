# Aquarium in the browser

The [live Aquarium page](https://eaglstun.github.io/guppylm/) runs the 9.1M-parameter
**Aquarium v7** fish in a Web Worker. The 9,240,980-byte (9.24 MB) model uses
conventional per-row int8 weights. Inference stays in the browser.

## Current model: v7, a herring and some kindness

v7 continues v6 for 2,000 steps (`runs/v7-k3/chat/model/step-2000.pt`). It adds a 20th creature, the
herring, and conversations that teach every trained creature to answer "i had a bad day" kindly. It overshoots: it
says "sorry" to about half of the good news it was never trained on (v6: about 1 in 20). Development loss went from
1.8265 to 1.8552. See [the v7 plan](../experiments/v7/plan.md) for the data and checks, and the
[read sheet](../experiments/v7/release/read.md) for sampled chats.

[release.json](model/release.json) records the checkpoint, model and tokenizer hashes. Ten browser-runtime
checks ([parity.json](../experiments/v7/release/parity.json)) match the int8-rounded Python checkpoint's
tokenization and greedy output token for token, including a 685-token conversation.

```sh
python3 tools/aquarium/export_web.py runs/v7-k3/chat/model/step-2000.pt \
  --tokenizer runs/v6-release/tokenizer.json --out web/model
node experiments/v7/release/verify.mjs   # after experiments/v7/release/reference.py
cd web && python3 -m http.server 8765
```

The published site is served from the `gh-pages` branch. The worker loads
`guppy.bin?v=7.0`; runtime, worker and persona URLs are versioned too.

## Previous release: v6, 1,024-token context

v6 was retrained from scratch with 1,024 positions: TinyStories pretraining, the
`aq-td` warm-up, then 15,000 chat steps (the release is the step-14,000 `best.pt`
of `runs/v6-guard/chat`). Its data is new and every generator allows release: none of
the research-licensed Qwen2.5-3B family rows that v5 to v5.2 used. It adds a 19th creature (the dolphin) and 588 long conversations
whose late questions ask for the visitor's name or something said hundreds of
tokens earlier. See [the v6 plan](../experiments/v6/plan.md) for the data and probe
results, and the [read sheet](../experiments/v6/release/read.md) for sampled chats.

Long chats now keep up to 944 prompt tokens (1,024 minus an 80-token reply), up from
432. `fitChat` in `guppy.js` always keeps the system prompt and drops the oldest exchanges
whole; when it has to drop, it drops down to about 708 tokens, so the next several turns
reuse the KV cache instead of re-reading the window. Over a 30-exchange test chat
([window.json](../experiments/v6/release/window.json)) that ran 2,101 prefill tokens past
the window instead of 13,216, and the old left-trim had cut the system prompt from every
one of those turns. In Chrome on an M4 Max, ordinary turns took 1.5–3 s and the turns that
drop history about 17 s. The model recalls names across that span; recall of other details (a color, an
object) is weak. Visitor text stays as typed on screen; the model reads a lowercase copy.

Eight browser-runtime checks ([parity.json](../experiments/v6/release/parity.json))
match the int8-rounded Python checkpoint's tokenization and greedy output token for
token, including a 685-token conversation that uses positions past 512; maximum
initial logit difference 0.0000148. In Node on an M4 Max, decoding takes 5 ms per
token with a short prompt and 9 ms near the full window; prefilling a full 935-token
window takes about 4.4 s. Phone timing has not been measured.

## Previous release: v5.2 lowercase

v5.2 was a 600-step lowercase continuation at 512 tokens, trained on 131,618 rows
that included Qwen2.5-3B family conversations. Its float checkpoint was lost; the
int8 file (`1be18da5…`) is on Hugging Face as tag `v5.2-lowercase-600`.

## Previous release: v5.1

V5.1 completed 15,000 chat fine-tuning steps with four noun-swap copies per eligible
dialogue. Its float checkpoint scored 2.0690 held-out persona loss in the
[quantization study](../QUANTIZATION.md). A 9.04 MB int8 export was followed by a
3.61 MB d4-compressed page release. Those are historical results, not scores of
the current lowercase model.

## Earlier browser model: Aquarium v4

The v4 checkpoint was trained in three stages: TinyStoriesV2-GPT4 pretraining
(`aq-pre`), 2,000 steps on TinyDialogues and ocean conversations (`aq-td`), and
15,000 steps of sea-creature chat fine-tuning (`aq-chat-v4`). Both chat stages kept
a 15% mix of TinyStories windows. See [the Aquarium experiment](../EXPERIMENT.md)
for the training and behavior results.

### What the v4 int8 browser experiment showed

Matrices and both embeddings use int8 weights with one float32 scale per row;
biases and LayerNorms stay float32. These held-out persona losses show the
quality change from rounding the same checkpoint to int8:

| Checkpoint | Float loss | Int8 loss |
| --- | ---: | ---: |
| `aq-chat-v2` | 2.1227 | 2.1230 |
| `aq-chat-v3` | 2.0550 | 2.0562 |
| `aq-chat-v4` | 2.0468 | 2.0470 |

For the v4 export, the JavaScript tokenizer matched `tokenizers` on 752 strings,
including Chinese, emoji, and accents. Greedy decoding matched PyTorch token
for token on its int8-rounded checkpoint. In Node on an M4 Max, generation took
about 5–6 ms per token, including the prompt. Long chats retain the last 432
conversation tokens, leaving room for an 80-token reply.

**Finding:** int8 made v4 practical to serve as a single browser file with
negligible measured loss. These v4 timing and parity checks were run locally;
they do not establish v5.1 or phone WebView speed.

## Experimental compressed reader: eight-weight codes

`tools/aquarium/quant/e8web/guppy_e8p.js` reads `guppy_e8.bin` (2,495,360 bytes) or
`guppy_e8_g128.bin` (2,590,080 bytes) beside it as 16-bit codes for eight-weight
chunks. It retains compressed weights in memory, using a 512 KiB lookup table
and fast Hadamard transforms. The tracked binaries came from a v5
noun-continuation experiment and are not served with the page; this reader is a
standalone experiment.

Run `node tools/aquarium/quant/bench_e8p_runtime.mjs` from the repository root
to compare a compressed payload with an int8 export of the **same decoded
model**. On Node 24/M4 Max, a 102-token prompt followed by 80 generated tokens
gave:

| Same-model weight path | Prompt | 80 generation steps | Counted storage after 182 tokens |
| --- | ---: | ---: | ---: |
| Int8 re-export | 465–469 ms | 662–676 ms | 18.53 MB |
| Direct 2.46 MB E8 | 539 ms | 713 ms | 13.23 MB |
| Direct 2.55 MB E8 g128 | 604 ms | 807 ms | 13.52 MB |

Direct JavaScript logits differed from the decoded Python model by at most
1.34e-5 over 32 sequential tokens. Counted storage includes the weight buffer,
lookup table, side tensors, scratch space, cached embeddings, and the same
9.44 MB K/V cache on both paths. It excludes JavaScript object and allocator
overhead.

**Finding:** keeping E8 codes compressed saved about 5 MB of counted memory
against an int8 export of the same model. In that paired run, generation was
about 8% slower for per-row scales and 19% slower for g128 scales. Absolute
Node timings varied across reruns, so compare codecs within one benchmark run.

### Confirmation with the completed v5.1 checkpoint

A separate v5.1 E8 g128 export produced another 2,590,080-byte browser binary.
Its direct-code runtime matched Python reference logits across 32 tokens
within 1.62e-5. In a paired Node 24/M4 Max run, 80 generated tokens took
407.0 ms (196.6 tokens/s) with E8 versus 363.4 ms (220.1 tokens/s) with an
int8 export of that same decoded model. Counted storage after 182 token IDs
was 13.52 MB versus 18.53 MB. That compressed E8 browser binary was a
validation export; that earlier page used a separate int8 export of v5.1.

The v5.1 result repeats the memory saving with a generation slowdown. Phone
WebView timing remains unmeasured. [Quantization notes](../QUANTIZATION.md)
give the quality probes, size accounting, and the other codecs tested.
