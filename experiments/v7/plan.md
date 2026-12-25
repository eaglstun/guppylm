# Aquarium v7: the herring

The 20th creature, inspired by the "submarine" sounds Sweden's navy recorded that turned out to
be herring letting out bubbles.

## Status (2026-12-25)

- [x] Conversations: 200 (809 exchanges), both sides written by
      Claude in-session. Text in `sources/herring/*.txt`; `python3 tools/aquarium/v7/herring.py`
      builds `sources/herring_v1.jsonl` (ids from 63,000,000).
  - 151 human and 49 creature visitors. 46 (23%) mention bubbles, ticking or submarines.
  - 160 short (2 to 6 exchanges, files 1 to 4) and 40 long (8 to 12, files 5 to 7). The long
    ones run 383 to 590 tokens, so none exercises the far half of the 1024 window. Nine end with
    the visitor asking for a detail given earlier; the herring does not repeat it in between.
  - The dolphin has 160 conversations and 1,070 exchanges.
  - No `thing` field: with it, `prepare` made noun-swapped copies that broke the jokes.
- [x] Persona: `herring` in `personas.py`, listed in `V7_PERSONAS`. `TRAIN_PERSONAS` is still the
      original 16, and `make_spec` is identical over 300k ids.
- [x] Trial `prepare` with the v6 sources plus the first 160 (before `thing` was removed): 160 of 160
      accepted, none lost to curation, evaluation splits identical to v6. It produced 820 rows; the
      20 noun copies are now gone. The 40 long rows came later and were checked only with
      `load_extra_sources` and the caps against the saved v6 splits. Expect about 1,000 rows from
      all 200. The full build chain has not been run.
- [x] Full build, 2026-12-25: `zsh experiments/v7/build.sh` -> `runs/v7/contract-v7-lowercase/`,
      134,822 rows (v6: 133,847), `train_A.json` sha256 field `226c6eb0...`. All 200 herring
      conversations survive as 1,000 rows (400 rename, 200 each base, memory, selfname), longest
      644 tokens. Evaluation splits and contract identical to v6; 0 exact Qwen2.5 replies; all
      lowercase. Other sources and creatures moved by at most 31 rows (caps reshuffle selection).
- [ ] Stage 3 training, then read the conversations.
- [ ] Before shipping: web `personas.json`, the page's creature list, room art, model cards.
