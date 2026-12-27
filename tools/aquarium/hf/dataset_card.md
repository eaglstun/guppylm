# Aquarium chat data

Synthetic conversations with sea creatures, written to teach a 9M-parameter model to play
a fish (9.07M from v6 on, whose 1,024-token context needs more position rows; 8.9M through v5.2). This is the training data behind Aquarium v5.2 (tag `v5.2-lowercase-600` of
[postpostmodern/aquarium-9M](https://huggingface.co/postpostmodern/aquarium-9M)), as far as it survives.
v6 was trained on a new set built from the same source corpora, with the
Qwen2.5-3B family rows replaced by Qwen3-1.7B ones, plus a dolphin and long conversations. That
set is here in full as the `v6` config: every row the v6 release trained on.
The current model, v7, continued from v6 on the `v7` config, also complete, which adds a herring and
conversations about good and bad days.

Code: [eaglstun/guppylm](https://github.com/eaglstun/guppylm). The generators and builders are
in [`tools/aquarium/`](https://github.com/eaglstun/guppylm/tree/main/tools/aquarium), and the v6 plan and release checks in
[`experiments/v6/`](https://github.com/eaglstun/guppylm/tree/main/experiments/v6).

**The v5.2 configs are not the complete v5.2 training set.** The full 131,618-row lowercase training set for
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
| `v6`                 |        133,847 train, 1,219 `development`, 300 `historical` | The complete v6 training set and its evaluation splits, all sources (see below)                   | MIT                                        |
| `v7`                 |                                            140,774 train | The complete v7 training set, all sources (see below)                                             | MIT                                        |

Sources inside the v5.2 library (the `source` column) include:

- `base`, `haiku`, `songs`, `family`: the corpora above.
- `talkie`: a whimsical 1930s visitor played by
  `postpostmodern/talkie-1930`, an Apache-2.0 model trained on
  pre-1931 text, with fish replies written by Claude and screened by Haiku agents.
- `grounded_copy`, `responsive`, `uppercase`, `talkie_vocabulary`, `recall_screen`: targeted
  additions and reviewed rewrites.

## The v6 set

`v6/train` is the exact set the v6 release trained on (row manifest sha256 `a6a7459f…`, recorded
in the model's training recipe): lowercased, augmented, curated rows, not sources.

| `source`             |   Rows | Written by                                                                               |
| -------------------- | -----: | ---------------------------------------------------------------------------------------- |
| `base`               | 50,298 | `qwen3-coder:30b` (the `dialogues` corpus)                                                |
| `haiku`              | 49,674 | Claude Haiku (the `haiku_dialogues` corpus)                                               |
| `songs`              | 15,179 | Claude Haiku                                                                             |
| `family`             | 12,794 | Qwen3-1.7B only: 3,168 conversations, twice the `family` config                          |
| `long`               |  2,940 | Claude Haiku, with the visitor played by The Reader In Cultural Theory (see below)        |
| `talkie`             |  1,580 | talkie-1930 visitors, Claude replies                                                     |
| `dolphin`            |    800 | Claude Haiku as the dolphin, The Reader as a visiting professor                           |
| `grounded_copy`      |    514 | Copy-teaching variants of `base` and `haiku` rows                                         |
| others               |     68 | Hand-authored targeted rows (`responsive`, `uppercase`, `talkie_vocabulary`, `recall_screen`) |

New in v6:

- **Long conversations**: 8 to 12 exchanges where the visitor gives a name and a detail early and
  asks for them near the end, so the answers sit hundreds of tokens back.
- **The dolphin**, a 19th creature, talking with a visiting professor.
- The visitor side of both was written live by The Reader In Cultural Theory, a local
  Qwen2.5-7B fine-tune (Apache-2.0).
- Memory rows no longer give a visitor a second, conflicting name.

The export checks that no assistant turn repeats a Qwen2.5-3B reply. `development` and
`historical` are the frozen evaluation splits shared with v5.2 (`historical` is the
held-out-persona set).

## The v7 set

`v7/train` is the exact set for v7's 2,000 steps on top of v6 (row manifest sha256 `3bdd9396…`). It is
the v6 recipe rebuilt with two new sources, both written by Claude, visitor and creature alike:

| `source`       |    Rows | What it is                                                                                |
| -------------- | ------: | ----------------------------------------------------------------------------------------- |
| `herring`      |   1,895 | 379 conversations, five versions of each: the 20th creature                            |
| `kindness`     |   5,030 | 1,006 conversations, five versions of each: sad news, happy news, and lookalike pairs     |
| all v6 sources | 133,849 | The v6 sources above, with some different name and noun swaps                             |

The five versions are the original, two name swaps, a memory question and a self-name question.

Training did not draw rows evenly: 12% of chat draws were herring and 18% kindness. Many kindness
conversations appear twice, once as a chat's opening and once after some ordinary talk. The evaluation splits
are v6's, so they are not repeated. The kindness rows worked too well: v7 also says "i am sorry" to
much good news, and the lookalike pairs did not fix it.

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

`v6` and `v7` have their own columns: `uid`, `id`, `parent_id`, `group_id`, `source`, `augmentation`,
`persona`, `name`, `user_kind`, `partner`, `topic`, `split`, `system`, `turns`, and `meta` (origin
file and line, curation, case transform, review notes).

```python
from datasets import load_dataset
ds = load_dataset("postpostmodern/aquarium-chat", "v7", split="train")
v6 = load_dataset("postpostmodern/aquarium-chat", "v6", split="train")
v52 = load_dataset("postpostmodern/aquarium-chat", "v52_release_sample", split="train")
```

## Personas

There are 18 creatures: guppy, goldfish, betta, clownfish, octopus, hermit crab, anglerfish,
seahorse, sea turtle, jellyfish, pufferfish, blue whale, lobster, sea star, reef shark, manatee,
narwhal, and mantis shrimp. v6 adds a 19th, the bottlenose dolphin, and v7 a 20th, the herring. The dolphin is only in the `v6` and `v7` configs, and the herring only in `v7`. Narwhal and mantis shrimp are held out of chat training as unseen
personas. The `held_out_personas` split of `dialogues` is theirs.

## Not included

Pretraining and warm-up used two public datasets, which are not copied here:

- [TinyStoriesV2-GPT4](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0).
- [TinyDialogues](https://huggingface.co/datasets/styfeng/TinyDialogues) (MIT).

The v5.2 lowercase stage and v6 chat training also replayed lowercased TinyStories. Generator
specs and model benchmarks are not included either. The 1,583 Qwen3-1.7B family conversations
generated after v5.2 are not in the `family` config, but v6 and v7 trained on them, so they appear in
`v6` and `v7`.

## Licenses

Everything except `qwen25_research` is released under MIT.

`qwen25_research` holds conversations written by Qwen2.5-3B, plus their augmented and
rewritten descendants, matched by the original row id. Qwen2.5-3B is distributed under the
Qwen RESEARCH LICENSE AGREEMENT. Use this config for non-commercial research or evaluation
only. See `LICENSE-QWEN`.

> Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

**Built with Qwen:** Aquarium v5, v5.1, and v5.2 were trained on data that includes these rows.
v6 and v7 were not: the `v6` and `v7` configs contain no Qwen2.5-3B output.

## Limitations

All of this is machine-written. It is simple, repetitive in places, and full of confident
fish facts that are not always true. Rows were filtered and many were reviewed, but not every
row was read by a person. Before training on the data, inspect it.
