# Aquarium

A 9.1M-parameter language model that plays a sea creature. Pick a tank, give the fish a name, and
talk to it through the glass. It answers in short lowercase sentences, it drifts, and it makes
things up. That is the point.

```sh
ollama run postpostmodern/aquarium            # Pebble the guppy
ollama run postpostmodern/aquarium:octopus    # Juniper the octopus
```

It's the model behind the [live Aquarium page](https://eaglstun.github.io/guppylm/), where it
runs in a browser tab. It grew out of [GuppyLM](https://github.com/arman-bd/guppylm) by arman-bd.

## The tanks

Every tag is the same weights with a different system prompt, so a second creature downloads in
a blink.

| Tag               | Who lives there                               |
| ----------------- | --------------------------------------------- |
| `latest`, `guppy` | Pebble, a curious and always hungry guppy     |
| `goldfish`        | Biscuit, cheerful and a little forgetful      |
| `betta`           | Duchess, dramatic and bossy                   |
| `clownfish`       | Coral, brave and protective of the anemone    |
| `octopus`         | Juniper, who loves puzzles and changing color |
| `hermit-crab`     | Marbleton, always looking for a better shell  |
| `anglerfish`      | Chip, patient, spooky, proud of the light       |
| `seahorse`        | Tilly, gentle, slow, and polite               |
| `sea-turtle`      | Tuppence, old, wise, and well traveled        |
| `jellyfish`       | Wobbleton, dreamy and drifting                |
| `pufferfish`      | Puff, nervous but sweet                       |
| `blue-whale`      | Sprinkles, huge, kind, and fond of long songs |
| `lobster`         | Fizzgig, grumpy but fair                      |
| `sea-star`        | Shadow, slow and very patient                 |
| `reef-shark`      | Fin, not as scary as people think             |
| `manatee`         | Bartholomew, sleepy and full of sea grass     |
| `dolphin`         | Echo, brilliant, curious, and funny           |
| `narwhal`         | Quilliam, shy and proud of the tusk             |
| `mantis-shrimp`   | Zephyrine, fierce and fast                    |

The narwhal and the mantis shrimp were held out of chat training, so they're meeting the world
for the first time.

## Make your own fish

The creature lives entirely in the system prompt. Write your own in the same shape:

```
>>> /set system you are gus, a sea otter who lives in a kelp forest. you are playful and always hungry.
```

The template it was trained on is
`you are {name}, {species} who lives in {habitat}. you are {traits}.`
The 19 species above are the ones it knows best.

## Talk in lowercase

Everything the fish trained on was lowercase. The website lowercases your messages for it;
Ollama can't, so type in lowercase (or lowercase your input in code) for the best fish.

## Details

- 9,070,080 parameters: 6 layers, 6 heads, d_model 384, learned positions, ReLU FFN,
  4,096-token byte-level BPE. (Ollama reports 10.6M because the tied output head is stored twice.)
- 1,024-token context. Long chats keep the system prompt and drop the oldest messages, and the
  fish can remember your name from early in the conversation.
- Packaged as a stock `gpt2` GGUF, so it runs on any Ollama. llama.cpp's GPT-2 uses GELU and
  Aquarium uses ReLU, so the FFN weights are scaled to make GELU behave as ReLU. That's why the
  file is F32 (43 MB). Greedy replies match the PyTorch reference except where two words are
  nearly tied.
- Defaults match the website: temperature 0.7, top-k 40, at most 80 tokens per reply.

## Training

Three stages from scratch at 1,024 tokens: TinyStoriesV2-GPT4, then TinyDialogues and ocean
conversations, then about 134,000 lowercase sea-creature chats written by Claude Haiku,
qwen3-coder:30b, and Qwen3-1.7B, including long conversations where the visitor gives a name
early and asks for it near the end.

## Limitations

It's a toy. It knows a children's-story vocabulary and its tank. It remembers your name but
usually not much else you told it, it contradicts itself, and it sometimes misspells its own
name. English only.

## Links

- Weights, `chat.py`, and the full model card: [postpostmodern/aquarium-9M](https://huggingface.co/postpostmodern/aquarium-9M)
- Training data: [postpostmodern/aquarium-chat](https://huggingface.co/datasets/postpostmodern/aquarium-chat)
- Code: [eaglstun/guppylm](https://github.com/eaglstun/guppylm)
- The story: [I grew a language model in a fishbowl](https://ai.ericeaglstun.com/practice/i-grew-a-language-model-in-a-fishbowl/)

MIT licensed.
