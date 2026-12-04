# Aquarium v6: new data, 1024-token context

v6 replaces the lost v5.2 training set with new data instead of trying to reproduce it byte
for byte. Three goals:

- Every generated row can be published under MIT. That means no Qwen2.5, and no output
  from Apple's on-device model.
- Conversations long enough to use a 1024-token context.
- Keep the v5.2 additions that survive in git.

## Status (2026-11-19)

- [x] Rebuild check: today's `prepare` reproduces the recorded contract-v3 `train_A`
      (`0979b47f…`), and `contract-v3` reproduces candidates A, B and C. The v5.2 builders are deterministic, and `data_aq` inputs match
      `audit-v3.json`.
- [x] Family, Qwen-free: `family/chat_v6.jsonl`, 3,168 rows, all Qwen3-1.7B (1,585 from
      `out_qwen3-1.7b.jsonl`, 1,583 from `out_qwen3-1.7b-p0.jsonl`; 770 of those generated
      2026-11-19, 17 specs failed validation). Built with `family_specs.py merge --to
      chat_v6.jsonl`. `chat.jsonl` is unchanged (sha256 `620293fc…`) and stays the recorded
      v5 to v5.2 input. Same quality as the half v5 already trained on: plain, sometimes
      wrong (a pink manatee with a fluffy tail).
- [x] Talkie visitors: `sources/talkie_whimsy_v1_reviewed.jsonl` (316 rows, now in git), rebuilt
      from the training library. Mixed case, with the 61 habitat revisions from
      `responsive-v2-reviewed` recorded in each row's `provenance.habitat_revision`.
- [x] Assembled 2026-11-19 with `experiments/v6/build.sh`: the v5.2 chain (prepare, uppercase v2,
      context, responsive, revise, lowercase) with `--family family/chat_v6.jsonl`, the dolphin
      as an extra source, and `sources/carry-forward-v6.jsonl` (14 rows; the 15th, id 50009104,
      was a Qwen2.5 family row). Result: `runs/v6/contract-v6-lowercase/train_A.json` in this
      worktree, 130,931 rows, manifest `bd5607a8…`. Checks: 0 assistant turns equal to a Qwen2.5
      reply, 0 rows from the old `family/chat.jsonl`, all lowercase, dolphin persona only on the
      800 dolphin rows (160 × augmentation), all 13 quarantine decisions applied.
  - Bug caught on the first build: adding the dolphin to `TRAIN_PERSONAS` shifted
    `make_spec(Random(id))` for every row stored without a system prompt, re-labelling about
    half the Haiku conversations as other species. `TRAIN_PERSONAS` is frozen at the original
    16 (checked identical to the pre-dolphin specs over 300k ids); new creatures go in
    `V6_PERSONAS`.
  - Lengths (`experiments/v6/lengths.py`, ChatML tokens): p50 228, p90 338, p99 464. Only 798
    rows exceed 512: 633 dolphin, 165 base. 81 dolphin rows exceed 1024 and will truncate.
      Everything else fits in 512, so the long-conversation rows below are what make 1024 matter.
- [x] Dolphin, the 19th creature (`tools/aquarium/v6/dolphin.py`): 160 conversations, 3 to 12
      exchanges (1,070 in total). The user side is written live by the local Reader model
      (`reader-7b-q8-ft`: The Reader In Cultural Theory, a Qwen2.5-7B fine-tune, Apache-2.0)
      as a visiting professor. Claude writes the dolphin (8 Haiku agents of 20 each, plus one
      in-session pilot). Output goes to `data_aq/dolphin/chat.jsonl`. The web
      `personas.json` and the page's creature list need a dolphin entry before v6 ships.
      Done 2026-11-19: 160/160. Audit: 48 of 1,070 visitor lines flagged. About 20 were the
      Reader's own voice and were kept. The cleaner had deleted words in `(...)`/`*...*`,
      leaving 7 holes, now filled with the dolphin's acknowledgments rewritten to match. Also
      fixed: 4 meta-commentary tails, comma runs, 1 Chinese line, 8 third-person narration
      lines, and 3 invented dolphin facts (a fish's heartbeat, breathing every 20 heartbeats,
      a lateral-line sense). Edits are pinned in `sources/dolphin_review_v1.json`
      (`dolphin.py review`). Use **`sources/dolphin_v1_reviewed.jsonl`**; the raw file and
      specs sit beside it.
- [x] Long conversations for 1024 tokens (`tools/aquarium/v6/long.py`), done 2026-11-19:
      640 written by 32 Haiku agents (20 each) with the Reader as visitor; 632 kept after
      `long_review.py`. Use **`sources/long_v1_reviewed.jsonl`** (raw and specs beside it).
  - Design: 8 to 12 exchanges, 40 per training creature. The visitor gives a name in exchange
    1 and a detail in exchange 2; two late memory questions ask for them. The questions are
    templated (the Reader drifted off the fact it was told to ask about) and the creature's
    answer must contain the fact, once.
  - Fixed during the run: an off-by-one in the answer check; the Reader mentioning the key
    word without stating the fact (the detail sentence is now appended); the creature and
    Reader repeating the name or detail before the question, which made the recall a copy
    from a few lines up (now rejected on both sides); a reply asking about the detail itself,
    which left the Reader no legal answer (now a REJECT telling the writer to change subject).
  - Review: vocative names before the name question stripped from 144 rows, doubled answers
    collapsed, 7 rows dropped where the detail was never stated, 1 dropped by hand (wrong
    visitor name, `sources/long_drop_v1.json`).
  - Result: all 1,264 recalls answered with the fact. Distance back to where the fact was
    last said: p10 380, p50 579, p90 789 tokens; 1,044 (83%) beyond 432, the 512 model's
    prompt window. Rows: p50 832 tokens; 62 exceed 1024, and 33 recall answers fall past
    1024 and are truncated in training.
- [ ] Stage 3 with long rows: `runs/v6-long/` (built `R=runs/v6-long zsh experiments/v6/build.sh`),
      133,847 rows, manifest `4c63300f…`. 588 of the 632 long rows survive curation (44 hit
      the 8-gram assistant cap); the first build kept only 240 because the templated memory
      questions hit `user_turn_cap` (fixed by rewording them, `eaf304d`). Rows over 512 tokens:
      3,728 (baseline set: 798). Same checks as the baseline set: 0 Qwen2.5 replies, 0 old
      family rows, all lowercase. Training `runs/v6-long/chat/` with the baseline's recipe,
      started 2026-11-19.
- [ ] Stage 3 baseline: the current v6 set (no long rows) from `runs/v6-td-1024/best.pt`,
      15,000 steps at `--seq 1024`, `runs/v6/chat-baseline/` in this worktree. A reference for
      what the long rows add.
- [ ] Model: 1024 positions, **retrained from scratch** (decided 2026-11-19).
  - [x] Stage 1, pretrain: done 2026-11-19, story_val 1.4136 (512-context `aq-pre`: 1.4127). Ran in the `exp/aquarium` worktree,
        `runs/v6-pre-1024/` (log `runs/v6-pre-1024.log`). Settings: `train_aq.py pretrain
        --steps 15000 --batch 16 --seq 1024 --lr 6e-4 --warmup 500 --seed 42`. That is the
        same token budget as `aq-pre` (245M). 9,070,080 params. `final.pt` is saved every
        1,000 steps; there is no resume flag.
  - [x] Stage 2, warm-up: the `aq-td` recipe at `--seq 1024` (2,000 steps, batch 32,
        TinyDialogues plus ocean), init `runs/v6-pre-1024/final.pt`, out `runs/v6-td-1024/`.
        Done 2026-11-19 at step 2,000: chat_val 2.327, held-out personas 3.276, story_val 1.500
        (512 `aq-td`: 2.288, 3.269, 1.542). Batch stays 32 because finetune pads one conversation per row.
  - [ ] Stage 3, chat: the v6 data at `--seq 1024`.

## Generators

| Allowed                              | Not allowed                    |
| ------------------------------------ | ------------------------------ |
| Claude (Haiku agents, in-session)    | Qwen2.5-3B (research license)  |
| Qwen3 family via Ollama (Apache-2.0) | Apple Foundation Models (`fm`) |
| talkie-1930 (Apache-2.0)             |                                |

The macOS license (`/Library/Documentation/License.lpdf`, Apple Intelligence section,
clause xii) forbids using output from Apple's Artificial Intelligence features "to train,
fine-tune, or improve another artificial intelligence model". `fm` is fine for trying
prompts or chatting, but never as a source of training rows or as a judge that filters
them.

## 1024-token context

At 512 tokens, the v5.2 release set truncated 140 `base` rows, and the browser keeps 432
prompt tokens. Longer context only helps if the data has longer conversations, so v6 needs
new long-form rows: 6 to 12 exchanges, callbacks to earlier turns, and memory that has to
reach back past 512 tokens. Measure the token-length distribution of the assembled set
before and after adding them.

The model needs `pos_emb` grown from 512 to 1024 rows. There are two ways:

1. **Retrain from scratch at `--seq 1024`**: TinyStories pretrain, `aq-td`, then chat. This
   is the clean option and costs the most.
2. **Extend v5.x**: copy or interpolate positions 512 to 1023 from the trained table, then
   continue at `--seq 1024`. This is cheaper. Its quality on long-range recall is unproven.

Decide after the data is assembled. Either way, these also change: `config.max_seq_len`, the
web runtime's history window (`max_seq_len - maxNew`), and the exporters' `pos_emb` size.

## Stage 3 results (2026-11-19)

Same recipe for both (init `v6-td-1024/best.pt`, 15,000 steps, seq 1024, seed 42); only the training set differs.

| run | train set | dev | base | haiku | songs | family | historical | story |
|---|---|---|---|---|---|---|---|---|
| `runs/v6/chat-baseline` | no long rows (`bd5607a8…`) | 1.832 | 1.682 | 2.037 | 2.104 | 1.540 | 2.106 | 2.033 |
| `runs/v6-long/chat` | + 588 long ×5 (`4c63300f…`) | 1.826 | 1.679 | 2.023 | 2.108 | 1.540 | 2.099 | 2.021 |

Recall probe (`experiments/v6/recall_probe.py`, forced choice of 8, 48 items per cell, held-out
personas, chance 0.125). Outputs: `runs/v6/probe/baseline_and_td.json`, `runs/v6-long/probe.json`.

- Name: both stage 3 models 100% out to ~850 tokens back (stage 2 is 25% by ~490). Mean margin
  baseline 19.3 → 14.1 nats from 0 to 12 fillers; long run 22.7 → 21.8, i.e. flat with distance.
- Color: baseline 0.10–0.27, at chance even with no filler; mean margin −1.8 to −2.6. Long run
  0.24–0.40, margin −1.5 at 0 fillers then ≈0 from 2 to 12. Pooled over 2–12 fillers ≈0.32 vs ≈0.18.
  Caveat: the long run's "untold" control also rose (0.10–0.25 vs 0.10–0.19), which is a
  probe-design correlation (items cycle names and personas with the same index), so read the
  color gain against its margins more than its accuracies.
- Samples (`runs/v6-long/samples/talk.txt`, two scripted chats per model, one seed): the long
  model answered "you brought a red kite today" where the baseline said "a ribbon". Both answered
  "do you remember my name?" with their own name. The long model misspelled "quilliam" twice in
  its first turn. Two chats prove nothing either way.

## Probe v2 and the visitor-name collision (2026-11-19)

Probe v1 cycled persona, creature name, visitor name and color on one index, which inflated the
"untold" control. v2 draws them independently with balanced targets, adds an untold-color
control, 96 items per cell (`runs/v6-long/probe_v2.json`). Both controls now sit at chance.
Color recall, 2–12 fillers: baseline 0.26, 0.24, 0.17, 0.14, 0.10, 0.13; long 0.34, 0.35, 0.43,
0.37, 0.34, 0.33 (CIs separate from 6 fillers on). Names: both 100%; long margin flat (~22).

Bug found while chasing "do you remember my name?" -> "yes, i am quilliam": the v5.2 `memory`
copy prepends a made-up visitor name to turn 1 and asks for it at the end, even when the visitor
already introduced themselves. In 86 long memory rows that trained "you are dev" mid-conversation
and "you are sunnyford" at the end, and ~250 other rows gave the visitor two names. The same
collision is in ~160 base/haiku/family rows (inherited from v5.2). `prepare --visitor-name-guard`
(commit `688f2ba`, off by default so the v5.2 rebuild is untouched) swaps the fact to
color/number/friend for rows with a self-introduction. Rebuilt as `runs/v6-guard` (same row counts,
identical dev rows); 0 injected visitor names remain on long rows. Stage 3 retraining in
`runs/v6-guard/chat` with the unchanged recipe.

Still open: the "i am quilliam" reply to "do you remember my name?" is not taught by wrong answers
(training replies to name questions say "you are X" in >99% of rows); re-check after the guarded run.
The misspelled "quilliiam" needs a bigger read.

Own-name spelling (`runs/v6-long/samples/selfspell.py`, 60 sampled "hi! who are you?" replies per
model, held-out personas and names): baseline 36 correct / 14 misspelled / 10 no name; long 38 / 12 / 10.
Mostly "tuppence" -> "tuppin/tuppleton/tuppot" and "zephyrine" -> "zephal". Shared by both models, so
not caused by the long rows; it is copying rare held-out names out of the system prompt.

## Guarded run (`runs/v6-guard/chat`, 2026-11-19)

| run | dev | base | haiku | songs | family | historical | story |
|---|---|---|---|---|---|---|---|
| baseline | 1.832 | 1.682 | 2.037 | 2.104 | 1.540 | 2.106 | 2.033 |
| long | 1.826 | 1.679 | 2.023 | 2.108 | 1.540 | 2.099 | 2.021 |
| long + guard | 1.827 | 1.680 | 2.024 | 2.103 | 1.553 | 2.101 | 2.020 |

Color recall (probe v2, 2–12 fillers): 0.30, 0.30, 0.34, 0.31, 0.29, 0.29; intervals overlap the
unguarded long run (0.33–0.43) and sit above the baseline. Names 100%, margin ~22 flat.
Own-name spelling 39 / 12 / 9 (same as the others).

"do you remember my name?" after 1–5 fillers, 48 sampled replies each (`runs/v6-guard/remember_name.py`;
the buckets are regex, so a few are misfiled): baseline names the visitor 16, introduces itself 29;
long 44 / 4; guard 43 / 5. The quirk was the baseline's; the long conversations fixed it, and the
earlier two-chat read had caught the long model on an unlucky sample. The guard does not change it.

Candidate: `runs/v6-guard/chat/model/best.pt`. It is not measurably better than the unguarded long
run (one seed each, so differences of this size are noise), but its data has no contradictory
visitor names.

## Release prep (2026-12-03)

Version `6.0`: `runs/v6-guard/chat/model/best.pt` (step 14,000, `0bd43650…`), exported with
`export_web.py` to `web/model/guppy.bin` (`f2e53534…`, 9,240,980 bytes, `pos_emb` 1024 rows).
Everything is in `experiments/v6/release/`:

- `reference.py` + `verify.mjs` -> `parity.json`: 8 cases, including the dolphin, a held-out
  narwhal and a 685-token conversation; greedy tokens identical, max logit error 1.5e-5.
- `int8_cost.py`: dev loss 1.8265 float, 1.8269 int8.
- `read.mjs` -> `read.md`: one sampled chat per room plus two long memory chats. Names recalled
  at ~600 tokens; the umbrella color was not.
- `dolphin-art.txt`: recipe for `web/art/room-dolphin.webp`.

Page: 19 rooms, dolphin "Echo", version strings `6.0`, footer and `web/README.md` rewritten.
Hugging Face: `export_hf.py --float` publishes the real float weights; the card is rewritten
for v6. Built locally to `runs/v6-release/hf/`; nothing published.

Context window (`fitChat`, `window.mjs` -> `window.json`): the browser keeps the system prompt
and drops whole old exchanges down to 75% of the 944-token room, with a monotonic `skip` in the
worker. Over the 14 of 30 turns past the window: 2,101 prefill tokens vs 13,216 for the old
left-trim, which also lost the system prompt on all 14. Chrome: 1.5–3 s per ordinary turn,
~17 s on the two drop turns. The HF `chat.py` has the same rule (`fit_chat`); `fit_cases.mjs` + `fit_check.py` check
the two give identical ids on 121 cases.
