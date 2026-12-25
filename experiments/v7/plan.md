# Aquarium v7: the herring

The 20th creature, inspired by the "submarine" sounds Sweden's navy recorded that turned out to
be herring letting out bubbles.

## Status (2026-12-25)

- [x] Conversations: 160 (419 exchanges, 2 to 6 each), both sides written by
      Claude in-session. Text in `sources/herring/*.txt`; `python3 tools/aquarium/v7/herring.py`
      builds `sources/herring_v1.jsonl` (ids from 63,000,000).
  - 120 human and 40 creature visitors. 37 (23%) mention bubbles, ticking or submarines.
  - Shorter than the dolphin's (160 conversations, 1,070 exchanges).
  - No `thing` field: with it, `prepare` made noun-swapped copies that broke the jokes.
- [x] Persona: `herring` in `personas.py`, listed in `V7_PERSONAS`. `TRAIN_PERSONAS` is still the
      original 16, and `make_spec` is identical over 300k ids.
- [x] Trial `prepare` with the v6 sources plus the herring (before `thing` was removed): 160 of 160
      accepted, none lost to curation, evaluation splits identical to v6. It produced 820 rows; the
      20 noun copies are now gone, so expect 800. The full build chain has not been run.
- [ ] Full build. `experiments/v6/build.sh` is unchanged; v7 needs
      `--extra-source herring=experiments/v7/sources/herring_v1.jsonl` in its `prepare` step.
- [ ] Stage 3 training, then read the conversations.
- [ ] Before shipping: web `personas.json`, the page's creature list, room art, model cards.
