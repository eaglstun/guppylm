# Agent notes: GuppyLM / Aquarium

This file is for Claude, Codex, and other agents working in this repo. It records facts that
are not in the code and were expensive to learn. Keep it current when they change.

## What this repo is

A fork of [arman-bd/guppylm](https://github.com/arman-bd/guppylm), a tiny fish-chat language
model. The active work is **Aquarium**: a 9.07M-parameter, 20-creature roleplay model (v7; 19 creatures in v6, 8.9M and 18 through v5.2) trained
in stages (TinyStories pretraining, `aq-td` warm-up, sea-creature chat). It runs in the
browser at https://eaglstun.github.io/guppylm/.

## Branches and worktrees

| Branch             | Worktree                               | Holds                                                                                          |
| ------------------ | -------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `dev`              | none of its own                        | Integration line: v5.2 tooling (`tools/aquarium/v52/`), `experiments/v52/`, tests              |
| `exp/aquarium`     | `~/Documents/dev/guppylm-exp-aquarium` | Original Aquarium work, quant studies, Talkie experiments, HF export tools, **and `data_aq/`** |
| `rebuild/v52-data` | `~/Documents/dev/guppylm-rebuild-v52`  | v6 and v7: data, training, release tooling (`experiments/v6/`, `v7/`), and the `web/` source the site serves |
| `main`             | `~/Documents/dev/guppylm`              | Published line: everything worth keeping from the other branches |
| `gh-pages`         | none of its own                        | The live site (v7.0). Switch to it or add a worktree to publish; see "v6.0 release" below |

`dev` and `exp/aquarium` have diverged. Merging them conflicts in `web/`, `QUANTIZATION.md`, and
`tools/aquarium/quant/`. Copy individual files across rather than merging casually.

On 2026-12-27 everything worth keeping from `exp/aquarium` was copied to `main`: the Talkie experiments
(`tools/aquarium/talkie/`), `amplify.py`, the d4 packer and benches, and the corrected `QUANTIZATION.md`. What is left
on that branch is older than `main`, plus the v5 d4 page and `web/model/guppy_d4.bin`. Don't merge it. The scripts look for
`data_aq/` and `runs/` in their own checkout, so run them from the `exp/aquarium` worktree or supply those files.

`data_aq/` (≈3.6 GB, gitignored) exists only in the `exp/aquarium` worktree. The v5.2 tools
take it by absolute path: `--data /Users/eeaglstun/Documents/dev/guppylm-exp-aquarium/data_aq`.
`runs/` is gitignored in every worktree; checkpoints live there.

## Never put runs in /tmp

The v5.2 work ran in worktrees under `/private/tmp/`. macOS cleaned them in November 2026, and
that deleted everything below:

- The v5.2 float checkpoint `runs/v52/lowercase-screen/model/final.pt` (sha256 `78b074f3…`).
- Its init, `runs/v52/full-v3-talkie-uppercase-v2-vocabulary-A/best.pt`.
- Every `runs/v52/contract-*` training set, including the 131,618-row release set
  `contract-lowercase-v1-reviewed` (train manifest sha256 `f847cbc9…`).
- The raw Talkie visitor conversations `runs/v52/talkie/whimsy-v1/chat*.jsonl`.

The worktree metadata was pruned on 2026-11-19, but the branches still exist. Put new worktrees
under `~/Documents/dev/`. Treat anything that took GPU hours or human review as worth
copying out of `runs/`.

What survived:

- `gh-pages` commit `4e86f4e`, `model/guppy.bin`: the v5.2 per-row int8 weights. `release.json`
  holds its hashes.
- `dev:experiments/v52/training-library/`: deterministic samples of all seven v5.2 training
  sets, the 15 carry-forward conversations, and `index.json`. The index records each set's
  hash, recipe, init/tokenizer/dev/historical hashes, and per-source row counts. These are
  the targets for verifying a rebuild.
- The library keeps every original Talkie base conversation.

## Hugging Face

- Model: [postpostmodern/aquarium-9M](https://huggingface.co/postpostmodern/aquarium-9M).
  `main` and tag `v7.0` are v7; tag `v6.0` is v6 (see below). Tag `v5.2-lowercase-600` is v5.2: float weights
  rebuilt from the int8 file. Built by
  `tools/aquarium/export_hf.py` from the gh-pages files. Python greedy output matches
  `guppy.js` token for token.
- Dataset: [postpostmodern/aquarium-chat](https://huggingface.co/datasets/postpostmodern/aquarium-chat).
  Source corpora plus training-library samples. Built by
  `tools/aquarium/export_hf_dataset.py OUT --ref dev`. Its v5.2 configs are samples (the full
  v5.2 set was lost); its `v6` and `v7` configs are complete.
- The default local HF token ("Macbook") is read-only. The stored "Macbook Write" token
  publishes; the user approved using it for these repos. Read it with
  `huggingface_hub.utils.get_stored_tokens()["Macbook Write"]` and pass it per call. Do not
  switch the default login.

## Licensing: Qwen2.5 rows in the family data

`data_aq/family/chat.jsonl` contains **1,572 rows written by Qwen2.5-3B** of 3,157. The
license is the Qwen RESEARCH LICENSE AGREEMENT: non-commercial, and models trained on its
output must display "Built with Qwen". On Oct 26 the raw file was renamed
`retired_qwen25-3b_research-license.jsonl`. A Qwen3-1.7B replacement for that half
(`out_qwen3-1.7b-p0.jsonl`) was generated but never merged, so v5, v5.1, and v5.2 all trained
on the Qwen2.5 rows.

- Identify them by row `id`, not text. Augmented descendants (name swaps, selfname, lowercase)
  keep the parent's `id` but change the text.
- Both HF cards carry the "Built with Qwen" notice. The dataset isolates these rows in the
  `qwen25_research` config.
- Any model trained on `family/chat.jsonl` as it stands needs the same notice. A Qwen-free
  model needs the family data rebuilt from Qwen3 output.

Other generators, all of which allow release:

- Claude Haiku: `haiku/`, `ocean/`, `songs/`, `memory/`, `selfname/`.
- Ollama `qwen3-coder:30b` (Apache-2.0): `dialogues.jsonl`.
- Qwen3-1.7B (Apache-2.0): the other half of family.
- talkie-1930 (Apache-2.0) plus Claude in-session: the Talkie visitor rows.

## The v5.2 training-set chain

The release set was built in nine steps, each a new `runs/v52/contract-*` directory. The
commands are in `experiments/v52/*.md` (start with `commands.md`):

1. `prepare` → `contract-v1` (frozen eval splits), then `contract-v3` (curation v3)
2. `respell` + `talkie_review` → `talkie/whimsy-v1/chat_reviewed.jsonl` (raw input lost; see above)
3. `prepare --extra-source talkie=…` → `contract-v3-talkie`
4. `uppercase` → `contract-v3-talkie-uppercase-v2`
5. `+ talkie_vocabulary` → `contract-v3-talkie-uppercase-v2-vocabulary-v1`
6. `append_context` → `contract-context-v2`
7. `responsive` → `contract-responsive-v1`
8. `revise_data` → `contract-responsive-v2-reviewed`
9. `lowercase --carry …carry-forward-original.jsonl` → `contract-lowercase-v1-reviewed`

The builders refuse to overwrite existing output. Use the pinned environment:
`uv run --python 3.10 --with torch==2.14.1 --with tokenizers==0.23.3 --with numpy==2.2.6`.

## Rebuild status (superseded by v6)

Track progress in `experiments/v52/rebuild.md` on `rebuild/v52-data`. The goal is to recreate
`contract-lowercase-v1-reviewed` and confirm it against `f847cbc9…` and the recorded per-source
counts. Then build a Qwen-free variant for a full, MIT-clean publish.

## Apple Foundation Models (`fm`) cannot generate training data

macOS 27 ships `fm`, a CLI for Apple's on-device model. Its terms defer to the macOS license.
The Apple Intelligence section of that license (`/Library/Documentation/License.lpdf`,
clause xii) forbids using its output "to train, fine-tune, or improve another artificial
intelligence model". Use `fm` for chatting or trying prompts only. Never use it to write,
rewrite, or screen training rows.

## Next version: v6

The user chose to stop reproducing v5.2 byte for byte. Instead, build new data and bump the
version. The plan and status live in `experiments/v6/plan.md`.

## v6.0 release (2026-12-03)

- Live on gh-pages since `ddc0ff6`. The commit's tree is `rebuild/v52-data:web` (`678dbf4`),
  parented on the previous gh-pages commit, so the push was a fast-forward: `git commit-tree
  <rev>:web -p origin/gh-pages`, then push that commit to `refs/heads/gh-pages`.
- Model: `runs/v6-guard/chat/model/best.pt` in the rebuild worktree (step 14,000, sha256
  `0bd43650…`). Backed up 2026-12-03, with `final.pt`, the exact training set
  (`contract-v6-lowercase`) and the init chain (`v6-pre-1024`, `v6-td-1024`), to iCloud Drive
  `Aquarium backups/v6.0/` (`SHA256SUMS` inside). Time Machine is not a backup here: its last
  run was 2026-09-24, and it skips `~/Documents/backups`.
- Release checks live in `experiments/v6/release/` (parity, int8 cost, read sheet, context
  window, Python/JS `fit_chat` agreement). Long chats keep the system prompt and drop whole old
  exchanges, in both `web/guppy.js` and the HF `chat.py`.
- On Hugging Face since commit `9285c791`, tag `v6.0`: the real float weights, built with
  `export_hf.py web/model OUT --float <best.pt>` into `runs/v6-release/hf/`. The v6 training
  set is the `v6` config of aquarium-chat (dataset commit `3785c8b9`), built with
  `export_hf_dataset.py OUT --ref dev --v6 runs/v6-guard/contract-v6-lowercase`, run from the
  exp/aquarium worktree because it reads `data_aq/` from the working directory. It refuses to
  build if any v6 reply repeats a Qwen2.5-3B one. Rebuilding `model.safetensors` changes its
  bytes (header key order) but not its tensors; don't re-upload it for that.

## v7.0 release (2026-12-27)

- Live on gh-pages since `09eda8e` (tree = `rebuild/v52-data:web` at `6b8481c`), on Hugging Face as `main` and tag `v7.0`
  of aquarium-9M (`e9a8a88b`), with its training set as config `v7` of aquarium-chat (`08fbd91f`).
- On Ollama since 2026-12-27, one tag per creature plus `:latest`, built with `tools/aquarium/export_gguf.py` (keep it F32).
  Ollama templates can't lowercase, so users' capital letters reach the model as typed. The model page README is
  edited on ollama.com; `ollama push` does not send it.
  In zsh write `"${M}:${t}"`: `$M:herring` is read as a history modifier.
- Model: `runs/v7-k3/chat/model/step-2000.pt` in the rebuild worktree (sha256 `7787dc92…`), 2,000 steps on top of v6's
  `best.pt`. `best.pt` in that folder is only v6 at step 0. Backed up to iCloud Drive `Aquarium backups/v7.0-candidate/`.
- Adds the herring (20th creature) and kind answers to bad news. Known flaw: it says "sorry" to about half of
  unseen good news. Three short runs did not fix it; see `experiments/v7/plan.md`.

## Goal: 1024-token context (done in v6)

The user wants the context raised from 512 to 1024 tokens. The model uses learned absolute
positions (`pos_emb`, 512 rows), so this changes the model and its training, not just a
setting. All of the following need to change together:
- `config.max_seq_len`.
- The trainers' `--seq`.
- The web runtime's history window (`guppy.js` keeps `max_seq_len - maxNew`, currently 432
  prompt tokens).
- The int8/d4 exporters' `pos_emb` size.

At 512, the v5.2 release set truncated 140 `base` rows. Plan the rebuilt data so those rows fit.

## Working conventions

- The shell is zsh. `$var:x` is a history modifier (`$b:web`, `$C:refs` silently mangle), and a
  string variable holding a command does not word-split. Brace variables (`${b}:web`) and use
  arrays for commands (`PY=(uv run …); $PY script.py`).

- Commits on `exp/*` and `rebuild/*` branches along the way are fine. Push only when asked.
- The user cares most about the fish's wonder and character. Treat scores as evidence, not
  verdicts. Read the conversations.
- Never claim a quality improvement from small sampled probes. Earlier notes are careful
  about this; keep them that way.
