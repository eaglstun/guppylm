# Aquarium in the browser

The aquarium fish (8.9M parameters) as a 3.61 MB compressed file, run by plain JavaScript in a Web Worker.
No runtime library, no server: `guppy.js` is the tokenizer, the model (with a KV cache), and the sampler.

On this branch the page serves `model/guppy_d4.bin` (not yet deployed; the live site runs v5.1 int8): the v5 noun-continuation checkpoint
(`runs/aq-chat-v5-noun-cont/final.pt`). v5 follows v4's three stages (TinyStoriesV2-GPT4 pretraining,
TinyDialogues and ocean conversations, then 15,000 steps of sea-creature chat) with song and family
conversations added to the chat stage, then a 400-step continuation on templated noun-copy chats.
`model/guppy.bin` is the previous v4 int8 model (9.04 MB), kept for rollback: point `worker.js` back at it.

    AQ_QUANT_CKPT=runs/aq-chat-v5-noun-cont/final.pt AQ_QUANT_OUT=runs/quant-d4 \
      python3 tools/aquarium/quant/stage4_tune.py vq 4 4096 --rot --steps 600 \
      --payload runs/quant-d4/v5noun-d4k4096-tuned600.pt
    AQ_QUANT_CKPT=runs/aq-chat-v5-noun-cont/final.pt \
      python3 tools/aquarium/quant/export_d4_web.py runs/quant-d4/v5noun-d4k4096-tuned600.pt web/model/guppy_d4.bin --check
    cd web && python3 -m http.server 8765    # then open http://127.0.0.1:8765

- **d4 format** (`guppy-d4-v1`): every four weights of each matrix and the tied embedding are one of
  4,096 learned shapes (12-bit index, two per 3 bytes), times a float16 scale per row, in a block-128
  Hadamard-rotated basis. `guppy.js` undoes all of that once at load (about 0.1 to 0.2 s) and re-rounds to
  int8 per row, so inference runs the same int8 code path as before. `pos_emb` is int8 per row; biases and
  LayerNorms are float16. Held-out persona loss of the decoded file: 2.0873 (full-size v5 noun: 2.0566).
- Parity: decoded in `guppy.js`, logits match the exporter's Python decode within 1.43e-5 over 32 tokens
  (`node tools/aquarium/quant/bench_d4.mjs web/model/guppy_d4.bin runs/quant-d4/ref.json`).
  The JS tokenizer matches `tokenizers` on 752 strings (Chinese, emoji, accents included).
- Speed (`tools/aquarium/quant/browser_bench.html`, M4 Max, 102-token prompt then 80 tokens):
  Safari 345 tok/s, Chrome 203, Firefox 199, the same as v4's int8 file in each browser.
  Phone timing has not been measured.
- Long chats keep the last 432 tokens of the conversation, leaving room for an 80-token reply.

Live at https://eaglstun.github.io/guppylm/ (the `gh-pages` branch is `git subtree split --prefix web` of this one).

## Experimental compressed weights

`guppy_e8p.js` reads `model/guppy_e8.bin` (2.50 MB) or `model/guppy_e8_g128.bin`
(2.59 MB) directly as 16-bit codes for eight-weight chunks. It keeps the weights compressed
in memory, with a 512 KiB lookup table and fast Hadamard transforms. These binaries come
from the v5 noun-continuation experiment; the live page uses the d4 file above.

`node tools/aquarium/quant/bench_e8p_runtime.mjs` from the repository root compares the
compressed reader with an int8 export of the same model. The compressed reader matches the
decoded Python model's logits to within 1.4e-5. It uses about 5 MB less counted resident
memory after a 182-token run. In the browser bench, the 2.59 MB version generates at
254 tok/s in Safari versus 345 for d4, 182 versus 203 in Chrome, and 194 versus 199 in Firefox.
See [the quantization notes](../QUANTIZATION.md) for quality probes and the exact size accounting.
