---
license: mit
language:
  - en
tags:
  - fish
  - character
  - roleplay
  - tiny-llm
  - from-scratch
  - text-generation
datasets:
  - postpostmodern/aquarium-chat
pipeline_tag: text-generation
---

# Aquarium v6

A 9.1M-parameter language model that plays a sea creature: a guppy, an octopus, a dolphin,
or one of 16 others. Give it a name and talk to it through the glass. It answers in short
lowercase sentences, it drifts, and it makes things up. That is the point.

v6 was retrained from scratch with a 1,024-token context, twice v5.2's, on new data with long
conversations, so it can remember your name from the start of a long chat.

This is the model behind the [live Aquarium page](https://eaglstun.github.io/guppylm/), which
runs it in a browser Web Worker with plain JavaScript. It grew out of
[GuppyLM](https://github.com/arman-bd/guppylm) by arman-bd and uses the same small
transformer at a longer context. The code, training tools, and v6 release notes are at
[eaglstun/guppylm](https://github.com/eaglstun/guppylm).

## Quick start

```sh
pip install torch tokenizers safetensors huggingface_hub
hf download postpostmodern/aquarium-9M --local-dir aquarium-9M
python aquarium-9M/chat.py --creature dolphin --name Echo
```

`chat.py` is the whole thing in about 150 lines: the model, the prompt format, and the sampler.

### Ollama

The same model is on Ollama as [postpostmodern/aquarium](https://ollama.com/postpostmodern/aquarium),
with one tag per creature:

```sh
ollama run postpostmodern/aquarium            # Pebble the guppy
ollama run postpostmodern/aquarium:octopus    # Juniper the octopus
```

It's packaged as a stock `gpt2` GGUF in F32. llama.cpp's GPT-2 uses GELU, so the ReLU FFN is
folded in by scaling `ffn_up` up and `ffn_down` down by 1,000. Greedy replies match `chat.py`
except where two tokens are nearly tied. Ollama can't lowercase what you type, so type in lowercase.

## Model

|                |                                                                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Parameters     | 9,070,080                                                                                                                             |
| Architecture   | Decoder-only transformer: 6 layers, 6 heads, d_model 384, ReLU FFN 768, pre-LayerNorm, learned positions, tied input/output embedding |
| Context        | 1,024 tokens                                                                                                                          |
| Tokenizer      | Byte-level BPE, 4,096 tokens (`tokenizer.json`, unchanged from v5)                                                                    |
| Special tokens | `0` pad, `1` `<\|im_start\|>`, `2` `<\|im_end\|>`                                                                                     |

## Prompt format

ChatML-style turns. **Lowercase the system prompt and every turn before encoding.** All chat
training data was lowercase.

```
<|im_start|>system
you are echo, a bottlenose dolphin who lives in the open sea near a sunny coast, with your pod. you are brilliant, curious, and funny, and you love puzzles, games, and new ideas.<|im_end|>
<|im_start|>user
what do your clicks tell you, echo?<|im_end|>
<|im_start|>assistant
```

The system template and all 19 creatures (species, habitat, traits) are in `personas.json`.
`narwhal` and `mantis_shrimp` were held out of chat training as unseen personas. Sample with
temperature 0.7 and top-k 40, and stop at `<|im_end|>` or after 80 tokens. Chats longer than
944 prompt tokens (1,024 minus the reply) keep the system prompt and drop the oldest
exchanges; `fit_chat` in `chat.py` does this the same way the browser does.

## Training

All three stages ran at sequence length 1,024.

1. **Pretraining** on TinyStoriesV2-GPT4: 15,000 steps, batch 16 (the same token budget as
   v5's 512-token pretraining).
2. **Conversation warm-up**: 2,000 steps on TinyDialogues and synthetic ocean conversations.
3. **Sea-creature chat**: up to 15,000 steps, batch 32, learning rate 2e-4, on 133,847 lowercase
   dialogue rows, with TinyStories windows as 15% of examples. This release is the step-14,000
   checkpoint, the lowest development loss (1.8265).

The chat rows rebuild the v5.2 data recipe (curation, a 1930-styled visitor, uppercase and
context variants, revisions) with these changes:

- **Long conversations**: 588 chats of 8 to 12 exchanges, written by Claude Haiku, where the
  visitor gives a name and a detail early and asks for them near the end. Most recall answers sit
  more than 432 tokens after the fact, out of reach of the 512-token model.
- **A dolphin**, the 19th creature: 160 conversations with a visiting professor.
- **Family conversations** written only by Qwen3-1.7B. v5 to v5.2 used Qwen2.5-3B for half of
  them; none of those rows are in v6.
- **No conflicting visitor names**: memory examples no longer give a visitor a second name
  when they have already introduced themselves.

The visitor side of the long and dolphin conversations was written by
The Reader In Cultural Theory, a local Qwen2.5-7B fine-tune (Apache-2.0). The rest of the
generated data came from Claude (mostly Haiku), Qwen3 models via Ollama (Apache-2.0), and
talkie-1930 (Apache-2.0).

The complete v6 training set is the `v6` config of
[postpostmodern/aquarium-chat](https://huggingface.co/datasets/postpostmodern/aquarium-chat), which
also holds the source corpora and the v5.2 samples.

## What the long context buys

A forced-choice probe on held-out personas, with the fact told early and filler turns between:

- **Names**: recalled 100% of the time out to about 850 tokens back, with a flat margin.
- **Other details** (a color): about 30% against 12.5% chance. Better than the same recipe
  trained without long conversations (about 18%), but far from reliable.

One seed per run, so differences of a few points are noise.

## Limitations

- It is a toy. It has no knowledge of the world beyond a children's-story vocabulary and its tank.
- It remembers your name, but usually not the other things you told it, and it contradicts itself.
- It sometimes misspells its own name, especially rare held-out names.
- It speaks English and only lowercase. Mixed-case input works poorly unless you lowercase it.
- It was judged by reading sampled conversations and by small probes, not by a benchmark.

## Files

| File                | What it is                                                          |
| ------------------- | ------------------------------------------------------------------- |
| `model.safetensors` | Float32 weights of the release checkpoint                           |
| `config.json`       | Architecture                                                        |
| `tokenizer.json`    | BPE tokenizer (`tokenizers` format)                                 |
| `personas.json`     | System template and the 19 creatures                                |
| `chat.py`           | Standalone model, prompt builder, and REPL                          |
| `web/guppy.bin`     | The browser's int8 file: JSON header, int8 rows, float32 row scales |
| `release.json`      | Version and SHA-256 hashes                                          |

`web/guppy.bin` rounds the matrices and embeddings to int8 with one float32 scale per row. On
the development split that costs 0.0004 nats (1.8265 float, 1.8269 int8), but greedy replies
from `chat.py` and from the browser can differ where two tokens are nearly tied.

The previous release is at tag `v5.2-lowercase-600`.
