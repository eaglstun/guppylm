# Aquarium chat data

Synthetic conversations with sea creatures, written to teach an 8.9M-parameter model to play
a fish. This is the training data behind Aquarium v5.2 (tag `v5.2-lowercase-600` of
[postpostmodern/aquarium-9M](https://huggingface.co/postpostmodern/aquarium-9M)), as far as it survives.
The current model, v6, was trained on a new set built from the same source corpora, with the
Qwen2.5-3B family rows replaced by Qwen3-1.7B ones, plus a dolphin and long conversations. That
set is not published here yet.

**This is not the complete v5.2 training set.** The full 131,618-row lowercase training set for
v5.2 was deleted along with a temporary working directory. What remains is listed below:

- The source corpora it was built from.
- A deterministic 1,504-row sample of the v5.2 set itself (`v52_release_sample` plus the
  matching rows in `qwen25_research`).
- Similar samples of six earlier v5.2 training sets.

The v5.2 set was built from these sources through name and noun swaps, memory and self-name
augmentation, hand-reviewed rewrites, and lowercasing. The sources and samples show what went
in, but you cannot rebuild the exact set from them.

## Configs

| Config               |                                                     Rows | Written by                                                                                        | License                                    |
| -------------------- | -------------------------------------------------------: | ------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `dialogues`          |                    11,874 train, 300 `held_out_personas` | `qwen3-coder:30b` via Ollama, from per-id specs                                                   | MIT                                        |
| `haiku_dialogues`    |                                                   12,000 | Claude Haiku agents, from the same spec format                                                    | MIT                                        |
| `ocean`              |                                                    2,000 | Claude Haiku: a child asks an adult about the sea                                                 | MIT                                        |
| `songs`              |                                                    3,200 | Claude Haiku: the user asks the creature for a song or poem                                       | MIT                                        |
| `family`             |                                                    1,585 | Qwen3-1.7B via Ollama: friends and family                                                         | MIT                                        |
| `memory`             |                                                    1,920 | Claude Haiku: persona-voiced (fact, question, answer) templates; `{V}` is filled at training time | MIT                                        |
| `selfname`           |                                                      640 | Claude Haiku: "What is your name?" answers; `{V}` is the creature's name                          | MIT                                        |
| `v52_library`        |                                                   10,696 | Samples of seven v5.2 training sets, all sources mixed                                            | MIT                                        |
| `v52_release_sample` |                                                    1,444 | The `f847cbc90a18` snapshot: the release's own training set                                       | MIT                                        |
| `carry_forward`      |                            14 `original`, 14 `lowercase` | Hand-reviewed favorites kept for future mixes                                                     | MIT                                        |
| `qwen25_research`    | 1,572 `family`, 492 `v52_library`, 1+1 `carry_forward_*` | Qwen2.5-3B, and rows derived from its output                                                      | **Qwen Research License (non-commercial)** |

Sources inside the v5.2 library (the `source` column) include:

- `base`, `haiku`, `songs`, `family`: the corpora above.
- `talkie`: a whimsical 1930s visitor played by
  `postpostmodern/talkie-1930`, an Apache-2.0 model trained on
  pre-1931 text, with fish replies written by Claude and screened by Haiku agents.
- `grounded_copy`, `responsive`, `uppercase`, `talkie_vocabulary`, `recall_screen`: targeted
  additions and reviewed rewrites.

## Format

Chat rows have a `system` prompt and `turns`, a list of `{role, content}` with `user` and
`assistant` alternating. The assistant is always the sea creature.

The library configs (`v52_library`, `v52_release_sample`, `carry_forward`, `qwen25_research`)
share one schema. The fields that vary between snapshots are kept as a JSON string in `meta`:
lineage, file and line of origin, the revision trail, and case transforms. The other columns
are:

- `snapshot`: the training-set hash prefix.
- `training_set`: its manifest path.
- `runs`: the training runs that used it.
- `uid`, `parent_id`, `group_id`: lineage within and across augmentations.

```python
from datasets import load_dataset
ds = load_dataset("postpostmodern/aquarium-chat", "v52_release_sample", split="train")
```

## Personas

There are 18 creatures: guppy, goldfish, betta, clownfish, octopus, hermit crab, anglerfish,
seahorse, sea turtle, jellyfish, pufferfish, blue whale, lobster, sea star, reef shark, manatee,
narwhal, and mantis shrimp. Narwhal and mantis shrimp are held out of chat training as unseen
personas. The `held_out_personas` split of `dialogues` is theirs.

## Not included

Pretraining and warm-up used two public datasets, which are not copied here:

- [TinyStoriesV2-GPT4](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0).
- [TinyDialogues](https://huggingface.co/datasets/styfeng/TinyDialogues) (MIT).

The v5.2 lowercase stage also replayed lowercased TinyStories. Generator specs, model
benchmarks, and the Qwen3-1.7B family conversations generated later but never trained on
are not included either.

## Licenses

Everything except `qwen25_research` is released under MIT.

`qwen25_research` holds conversations written by Qwen2.5-3B, plus their augmented and
rewritten descendants, matched by the original row id. Qwen2.5-3B is distributed under the
Qwen RESEARCH LICENSE AGREEMENT. Use this config for non-commercial research or evaluation
only. See `LICENSE-QWEN`.

> Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

**Built with Qwen:** Aquarium v5, v5.1, and v5.2 were trained on data that includes these rows.

## Limitations

All of this is machine-written. It is simple, repetitive in places, and full of confident
fish facts that are not always true. Rows were filtered and many were reviewed, but not every
row was read by a person. Before training on the data, inspect it.
