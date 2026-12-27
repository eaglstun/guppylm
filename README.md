<p align="center">
  <img src="assets/guppy.png" alt="GuppyLM" width="400"/>
</p>

<h1 align="center">GuppyLM</h1>
<p align="center"><em>Tiny language models that think they're fish. Train one, chat with twenty, and see how small they can get.</em></p>

<p align="center">
  <a href="https://eaglstun.github.io/guppylm/"><img src="https://img.shields.io/badge/Try_Aquarium_v7-in_Browser-64ffda?style=for-the-badge&logo=webassembly&logoColor=white" alt="Aquarium v7 browser demo"/></a>
  <br/><br/>
  <a href="https://huggingface.co/postpostmodern/aquarium-9M"><img src="https://img.shields.io/badge/🤗_Model-aquarium--9M-orange" alt="Aquarium model"/></a>&nbsp;
  <a href="https://huggingface.co/datasets/postpostmodern/aquarium-chat"><img src="https://img.shields.io/badge/🤗_Dataset-aquarium--chat-blue" alt="Aquarium dataset"/></a>&nbsp;
  <a href="https://huggingface.co/arman-bd/guppylm-9M"><img src="https://img.shields.io/badge/🤗_Model-guppylm--9M-orange" alt="Original Guppy model"/></a>&nbsp;
  <a href="https://huggingface.co/datasets/arman-bd/guppylm-60k-generic"><img src="https://img.shields.io/badge/🤗_Dataset-guppylm--60k-blue" alt="Original Guppy dataset"/></a>
  <br/>
  <a href="https://colab.research.google.com/github/arman-bd/guppylm/blob/main/train_guppylm.ipynb"><img src="https://img.shields.io/badge/Train_in-Colab-F9AB00?logo=googlecolab" alt="Train in Colab"/></a>&nbsp;
  <a href="https://colab.research.google.com/github/arman-bd/guppylm/blob/main/use_guppylm.ipynb"><img src="https://img.shields.io/badge/Chat_in-Colab-F9AB00?logo=googlecolab" alt="Chat in Colab"/></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License"/></a>
</p>

---

> **Training your own language model is not magic.**
> No PhD, no GPU cluster. One Colab notebook, about five minutes, and you have a working LLM built from scratch: data, tokenizer, model, training loop, and inference. It won't write your essays. It will show you every gear in the clock, so the big models stop feeling like black boxes.

```
You> hi guppy
Guppy> hi there. i just found a nice spot near the rock. the temperature feels nice.

You> what is the meaning of life
Guppy> food. the answer is always food.

You> tell me a joke
Guppy> what did the fish say when it hit the wall. dam.

You> goodnight guppy
Guppy> ok sleep time. i was following a bubble but now i'll stop. goodnight tank. goodnight water.
```

---

## Two fish in this tank

This repo holds two models. They're the same size; one of them just has a bigger tank.

|                 | **Original Guppy**                                                 | **Aquarium v7**                                                                  |
| --------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| Who it is       | One fish named Guppy                                               | 20 sea creatures: a guppy, an octopus, a dolphin, a herring, and 16 more         |
| Parameters      | 8.7M                                                               | 9.07M                                                                            |
| Context         | 128 tokens (one question at a time)                                | 1,024 tokens (long chats; it can remember your name)                             |
| Training        | 60K template conversations, ~5 min on a T4                         | Stories, then a dialogue warm-up, then multi-turn persona chats                  |
| Runs in browser | [Upstream demo](https://arman-bd.github.io/guppylm/) (ONNX + WASM) | [This fork's demo](https://eaglstun.github.io/guppylm/) (9.24 MB int8, plain JS) |
| Weights         | [arman-bd/guppylm-9M](https://huggingface.co/arman-bd/guppylm-9M)  | [postpostmodern/aquarium-9M](https://huggingface.co/postpostmodern/aquarium-9M)  |

The original GuppyLM is by [arman-bd](https://github.com/arman-bd/guppylm). This fork adds Aquarium, a pile of experiments, and some fixes to the data generator.

---

## Quick start

**☞ Just want to say hi?** Open the [browser demo](https://eaglstun.github.io/guppylm/), pick a creature, and type. Everything runs in your tab: no server, no API key, nobody reading over your shoulder.

**Chat with Aquarium from Python:**

```bash
pip install torch tokenizers safetensors huggingface_hub
hf download postpostmodern/aquarium-9M --local-dir aquarium-9M
python aquarium-9M/chat.py --creature dolphin --name Echo
```

`chat.py` is the whole model, prompt format, and sampler in about 150 lines. Worth a read.

**Train your own Guppy:** open the [training notebook](https://colab.research.google.com/github/arman-bd/guppylm/blob/main/train_guppylm.ipynb), set the runtime to **T4 GPU**, and **Run all**. It builds the dataset, trains a tokenizer, trains the model, and tests it. Then upload it to Hugging Face or download it. (The [chat notebook](https://colab.research.google.com/github/arman-bd/guppylm/blob/main/use_guppylm.ipynb) skips the training and talks to the published model.)

**Chat with Guppy locally:**

```bash
pip install torch tokenizers
python -m guppylm chat                              # interactive
python -m guppylm chat --prompt "tell me a joke"    # one question, one answer
```

☞ Guppy's 128-token context fills up fast in interactive mode, and the answers get worse as it does. A fish that forgets is on-brand; a fish that mumbles isn't. Single prompts work best.

**Serve the browser build yourself:**

```bash
cd web && python3 -m http.server 8765   # then open http://127.0.0.1:8765
```

[web/README.md](web/README.md) covers the export and the runtime.

---

## What the experiments showed

Each row comes from its own model and dataset, so compare numbers within a row, not across rows. The [experiment guide](experiments/README.md) has the details.

| Question                              | Short answer                                                                                                                                      | Read more                                                              |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| How small can Guppy get?              | A 1.07M model (4 layers × 128 wide) was still recognizably Guppy (eval loss 0.408 vs 0.385 for 8.73M). At 404K and below, it stopped being Guppy. | [Size](experiments/size.md)                                            |
| Was the original eval testing memory? | Mostly, yes: 77.3% of eval pairs also appeared in training. Fixing the generator raised unique replies from 19.4% to 42.6%.                       | [Data diet](experiments/data.md), [generator fix](MEMORIZATION_FIX.md) |
| Is the fish personality special?      | No. A dog trained the same way had the same limits: it didn't copy new nouns, and it broke on prompts past ~40 tokens.                            | [Persona](experiments/persona.md)                                      |
| Can it go faster?                     | A KV cache took CPU generation from 369 to 1,166 tokens/s. On MPS the gain was small (153 to 171).                                                | [Speed](experiments/speed.md)                                          |
| How far can Aquarium shrink?          | On v5.1, a 4-bit shape catalog fit in ~3.6 MB for a small loss (2.0897 vs 2.0690 float). An E8 code got to 2.55 MB at 2.2040.                     | [Quantization](QUANTIZATION.md), [compression](experiments/README.md)  |

The compression reports count bytes differently (estimated payload, tensor payload, or file size), and each one says which. The live site uses plain int8; the fancier formats are still experiments.

---

## How Aquarium was raised

1. **Read stories.** Pretrained on TinyStories, so it knows how sentences go.
2. **Practice talking.** A short warm-up on everyday dialogue.
3. **Become a sea creature.** Multi-turn chats, each with a system prompt saying who it is. Names and unfamiliar nouns get swapped around so it learns to copy what you say instead of reciting.
4. **Hold a long conversation.** v6 added long chats at 1,024 tokens, where something said early gets asked about later.
5. **Learn some manners.** v7 added a herring, plus chats about good and bad days. Tell a fish you had a bad day and it's usually kind now. Tell it you got promoted and it may be just as sorry for you. We're calling that empathy with poor aim.

Two creatures, the narwhal and the mantis shrimp, were left out of chat training, so you can watch it play a part it never rehearsed.

- Plans and results: [v7](experiments/v7/plan.md), [v6](experiments/v6/plan.md)
- Release checks: [v7](experiments/v7/release/), [v6](experiments/v6/release/)
- Full training sets: the `v7` and `v6` configs of [aquarium-chat](https://huggingface.co/datasets/postpostmodern/aquarium-chat)
- Training details, and what it still gets wrong: the [model card](https://huggingface.co/postpostmodern/aquarium-9M)

Checkpoints aren't committed. Earlier runs (v4, v5.1) are written up in [EXPERIMENT.md](EXPERIMENT.md). Each version trained on different data, so their losses aren't a ranking.

---

## Under the hood

Both models are the same plain decoder-only transformer, with nothing fancy bolted on:

|                 |                                                                       |
| --------------- | --------------------------------------------------------------------- |
| Layers × heads  | 6 × 6                                                                 |
| Hidden / FFN    | 384 / 768 (ReLU)                                                      |
| Vocab           | 4,096 BPE (Aquarium's is byte-level, so capitals and accents survive) |
| Norm, positions | LayerNorm, learned position embeddings                                |
| Output head     | Tied to the input embeddings                                          |

**About the original dataset.** [guppylm-60k-generic](https://huggingface.co/datasets/arman-bd/guppylm-60k-generic) has 60,000 single-turn samples (57K train / 3K test) across 60 topics, from greetings to the meaning of life (food). It's great for learning the pipeline. Its generator, though, filled many template slots once at load time and then reused them, so only 19.4% of replies were unique. This fork fills them per sample and removes eval duplicates. [MEMORIZATION_FIX.md](MEMORIZATION_FIX.md) has the numbers.

```python
from datasets import load_dataset
ds = load_dataset("arman-bd/guppylm-60k-generic")
print(ds["train"][0])
# {'input': 'hi guppy', 'output': 'hello. the water is nice today.', 'category': 'greeting'}
```

---

## Where things live

```
guppylm/          The original Guppy: model, data generator, training loop, chat
tools/
  aquarium/       Aquarium data, training, probes, and exporters (hf/ holds chat.py and the cards)
  export_onnx.py  Original Guppy → quantized ONNX
web/              Aquarium browser demo: index.html, guppy.js runtime, worker, v7 int8 model
docs/             Original Guppy browser demo (ONNX + WASM)
experiments/      Every measurement above, with the scripts that made it
tests/            pytest suite
```

---

## Why it's built this way

**Why so plain?** So you can read all of it. Standard attention, a ReLU FFN, and LayerNorm keep the code small. Nobody here has run a controlled test of whether GQA, SwiGLU, or RoPE would help at this size, so we're not claiming they wouldn't.

**Why synthetic data?** Every training example is readable, so you can trace a behavior back to where it was learned. The catch: templates run out of variety sooner than you'd think (see that 19.4% above).

**Why does Aquarium get a system prompt and Guppy doesn't?** Guppy was always the same fish, so its prompt never changed and taught nothing. Aquarium's prompt says who it is this time, and a 9M model turns out to listen.

**Why not just use a bigger model?** Where's the fun in that?

---

## License

MIT; see [LICENSE](LICENSE). The original GuppyLM is by [arman-bd](https://github.com/arman-bd/guppylm). Read how it was built on [Medium](https://arman-bd.medium.com/build-your-own-llm-in-5-minutes-i-made-mine-talk-like-a-fish-e20c338a3d14) or [LinkedIn](https://www.linkedin.com/pulse/build-your-own-language-model-5-minutes-i-made-mine-hossain--supif/).

<!-- GitAds-Verify: UW3VONXNDRGEZ2O7RF4N2PFHSUR3DUJB -->
