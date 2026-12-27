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
- [x] Stage 3 training, 2026-12-25: 15,000 steps in 10,477 s, `runs/v7/chat/model/`. `best.pt` is
      step 15,000. Loss, v7 best (step 15,000) vs shipped v6 (step 14,000): development 1.8247 vs
      1.8265, base 1.6770 vs 1.6807, haiku 2.0213 vs 2.0214, songs 2.1076 vs 2.1008, family 1.5452
      vs 1.5511, story 2.0160 vs 2.0072, historical 2.0993 vs 2.0946. No herring in any of these.
- [x] Read the conversations (`talk.py`, `herring_check.py`; transcript `runs/v7/talk/talk.txt`).
  - **The herring is not ready to ship.** It knows its name and sometimes its species (asked what
    kind of fish it is, it says herring in 7 of 24 samples; v6 0 of 24), and it has good moments, but
    many replies are broken, and it rarely explains the bubbles or the school. Once it called itself Nora, the
    visitor's name.
  - Likely cause, untested: 1,000 rows against about 8,000 for each original creature. The
    dolphin has only 800 rows and reads more smoothly, so row count may not be the whole story.
  - Older creatures: no ticking, navy or school talk leaked in. Bubble mentions 14 vs 7 for v6 in 456
    replies, mostly ordinary ones (guppy's filter, dolphin); too few to call a change.
  - Recall probe: name 100% at every distance shown for v7; color 44-65% vs 25-44% for v6. One run
    each and wide intervals, so not a claimed improvement.
- [x] Round 2 data, 2026-12-25. What differed from the dolphin was text, not rows: round 1 herring
      replies averaged 15 words (dolphin 43), 96k assistant tokens against 335k, nearly all
      one-off jokes, and only 25 distinct replies said "herring". Added 400 conversations (files `8_` to `a4_`,
      about 28 words a reply) that answer plainly and restate the core facts in many wordings: who it is, the
      school, the bubbles, plus daily life and visitors whose names and gifts it must recall.
      Built with `R=runs/v7-r2 zsh experiments/v7/build.sh`: 136,833 rows, 3,000 herring, hash
      `22245048...`; evaluation rows identical to round 1, other creatures moved by at most 30 rows.
- [x] Round 2 training, 2026-12-25: `train_r2.sh` -> `runs/v7-r2/chat/model/`, best at step 15,000.
      Two changes from round 1: the data, and `--source-share herring=0.05` (rows drawn with
      replacement), so this run cannot say which one caused what.
      Development 1.8353 (round 1 1.8247, v6 1.8265), slightly worse in base, haiku and songs.
- [x] Read round 2 (`fresh_check.py`, questions absent from training, 16 samples each; `talk.py`;
      transcripts in `runs/v7-r2/talk/`). **Still not ready to ship.**
  - Better: names its species 13 of 16 (round 1 3, v6 0); explains the noise 10 (2, 2), the bubbles
    8 (3, 1). These are loose keyword matches; many matching replies are still muddled.
  - Worse: it loops on "i am a herring". 78 of 144 replies say it and 37 say it twice or more
    (round 1: 15 and 1). Sentences are still often broken, and it called itself Nora once more.
  - Likely cause: 137 of the 837 new replies (16%) contain that phrase. The octopus, guppy and
    turtle name themselves in 3 to 5% of theirs. The 5% share then repeated each row about 7 times.
  - Older creatures: no herring, ticking or navy talk. Recall probe: name 100%, color 31-56%.
- [x] Round 3 data, 2026-12-25: "I am a herring" cut from 137 to 24 of the 837 new replies, kept mainly
      where a visitor asks what it is. No other new text. Built with `R=runs/v7-r3 zsh experiments/v7/build.sh`:
      136,833 rows, 3,000 herring, hash `f7462a80...`; evaluation rows identical, others moved by at most 30.
- [x] Round 3 training, 2026-12-25: `train_r3.sh` -> `runs/v7-r3/chat/model/`, without `--source-share`.
      Best at step 15,000. Development 1.8270 (v6 1.8265, round 1 1.8247, round 2 1.8353).
- [x] Read round 3 (same questions and seeds as round 2; transcripts in `runs/v7-r3/talk/`).
      **Still not ready to ship.**
  - Looping mostly gone: 31 of 144 replies say "i am a herring", 8 say it twice or more (round 2: 78, 37).
  - Some knowledge slipped, of 16, round 2 -> 3: species 13 -> 9, bubbles 8 -> 6, submarine 15 -> 12,
    turning 9 -> 4, noise 10 -> 9. Loose keyword matches. Recall name 12, item 14.
  - Sentences are still often broken, and it called itself Nora again (third round running).
  - Older creatures: no herring, ticking or navy talk in 456 replies. Recall probe: name 100%, color 50-58%.
  - Text per creature in training: the original 16 have about 1,620-1,790 conversations and 9,200-10,500
    distinct replies each; herring 600 and 2,426; dolphin 160 and 1,270 (but 43 words a reply).
    The dolphin reads better on less, so amount alone may not explain the broken sentences. Untested
    idea: the herring text is too full of jokes and idiom; the older creatures use plainer sentences.
- [x] Round 4 data, 2026-12-26. The style idea above was only weakly supported: herring sentences are as
      long as the others' (rare words 8% against 4-7%). `matched_check.py` asks several creatures the same
      questions (`talk.py` asks the herring harder ones): the manatee answers cleanly and the herring
      does not. The clearer gap is coverage: "what do you eat", "where do you live" and "do you have friends"
      had 1 herring answer each; the manatee had 50, 34 and 21.
  - `tools/aquarium/v7/herring_everyday.py` composes 750 plain conversations from hand-written questions and
    answers in `sources/herring_bank.txt` (367 distinct answers before names and gifts are filled in).
    126 of the 160 short round 1 joke conversations moved to `sources/herring_retired/`; 34 kept.
  - 1,224 conversations offered, 1,196 survive curation as 5,980 rows of 139,776, hash `145c75e0d17d...`.
    Evaluation rows identical to round 3; other creatures moved by at most 35 rows.
  - None of the `fresh_check.py` final questions are in training. Several `matched_check.py` ones now are, so
    for the herring that check no longer measures unseen questions.
- [x] Round 4 training, 2026-12-26: `train_r4.sh` -> `runs/v7-r4/chat/model/`, same settings as round 3.
      Best at step 15,000. Development 1.8318 (round 3 1.8270, v6 1.8265).
- [x] Read round 4 (transcripts in `runs/v7-r4/talk/`). **Still not ready to ship.**
  - Everyday questions (`matched_check.py`) read much more clearly than round 3: home, food, friends, goodnight.
    These are now trained questions, so this shows it learned them, not that it generalizes. "I had a bad
    day" still goes wrong ("that is good, friend").
  - Untrained questions (`fresh_check.py`) are about where they were, of 16, round 3 -> 4: species 9 -> 7,
    bubbles 6 -> 5, noise 9 -> 9, submarine 12 -> 10, school 15 -> 14, turning 4 -> 8, whale 9 -> 9,
    recall name 12 -> 12, item 14 -> 16. Loose keyword matches; many matching replies are still muddled.
  - "I am a herring" in 26 of 144 replies, twice or more in 5 (round 3: 31, 8). Did not call itself Nora in
    `talk.py`, the first round without it; that is one script with few samples.
  - Plainer, and some of it bland: stories and dreams are thin.
  - Older creatures: no school or herring talk in 456 replies; 9 mention bubbles, as in round 3.
    Recall probe: name 100%, color 29% at distance 0 (round 3 the same), 48-54% beyond.
  - `unseen_check.py` (new) asks the herring, manatee, octopus and guppy 8 untrained questions. The
    older creatures often miss the question too, but fall back on their own world (den, castle, sea
    grass) or guess at the object ("a radio? i think it is a box that talks"). The herring falls back on
    "i am a herring" or loses the sentence. So part of the trouble is the model's size, and part is that
    the herring has little of its own to fall back on. Untested idea for a round 5: many odd questions and
    human objects, answered through a few concrete herring things.
  - "Gip" as a name (herring, dolphin, narwhal) appears in no training row; the model makes it up. Round 3 did too.
- [x] Round 5 data, 2026-12-26. Each original creature has about 1,800 rows about a human object ("a clock? i think
      it is a box that...") and 1,400-2,200 replies that open that way (octopus, guppy, manatee counted). The
      herring had 0 rows with an object and 175 such replies.
  - `herring_things.py` composes 450 conversations from hand-written text in `sources/herring_things.txt` (76
    objects), `herring_odd.txt` (odd questions, dreams, stories) and `herring_care.txt` (sympathy). They lean on a few
    concrete herring things: moonlight on scales, the turn, Gerald, ticking, green lights in the sky.
    Everything from round 4 is kept.
  - 1,674 conversations offered, 1,646 survive as 8,262 rows of 142,050, hash `6410da6db473...`; 1,977 about an object.
    Evaluation rows identical; other creatures moved by at most 30 rows. "I am a herring" in 1.0% of replies.
  - A first build lost 160 conversations: the new text reused round 4's "what is my name?" wordings, and the builder allows
    each visitor line 40 uses. New text needs its own wordings.
  - No `fresh_check.py` final question or `unseen_check.py` question is in training. The new text avoids ladders,
    letters and radios, but older herring text mentions radios and letters a little, and "what would you do with ...?" is now a
    trained question form. Shadows and seals "behind you" are trained too, in other words.
- [x] Round 5 training, 2026-12-26: `train_r5.sh` -> `runs/v7-r5/chat/model/`, same settings as rounds 3 and 4.
      Best at step 15,000. Development 1.8347 (round 4 1.8318, v6 1.8265).
- [x] Read round 5 (transcripts in `runs/v7-r5/talk/`). **Not ready to ship; no clear gain over round 4.**
  - `fresh_check.py`, of 16, round 4 -> 5: species 7 -> 1, bubbles 5 -> 10, noise 9 -> 9, submarine 10 -> 13,
    school 14 -> 11, turning 8 -> 2, whale 9 -> 9, recall name 12 -> 10, item 16 -> 15. Loose keyword matches.
    On the species question it usually says "i am pip" and leaves the herring out.
  - "I am a herring" in 17 of 144 replies, twice or more in 3 (round 4: 26, 5). No "Gip"; not Nora in `talk.py`.
  - Objects (`object_check.py`, new): it now guesses ("a clock? i think it is a thing that ticks and ticks"), but
    muddles the ones it was trained on. Untrained objects (trombone, stapler) mostly fall apart; the octopus struggles
    with those too. Sympathy is better: "i am sorry" to a lost job and to most bad days.
  - Older creatures: no herring, ticking or Gerald in 456 replies; 18 mention bubbles (rounds 3 and 4: 9). Recall
    probe name 100%, color 50-56% from distance 2. `talk.py`'s "bubbles/ticks" total also counts "submarine",
    which every creature is asked about, so its 52 is not a leak count.
  - The narwhal, held out of training, and the dolphin, with 800 rows, make fuller sentences than the herring with 8,262.
    So the amount of herring text is not the limit.
  - `shared_phrasing.py` (new): 23% of the herring's 4-grams also appear in another creature's replies (others 30-40%),
    and 43% of its replies pick up a word from the visitor's line (others 56-63%). It has 4,349 distinct visitor
    lines (others about 10,500-11,700). Rounds 4 and 5 were composed by joining separate question-and-answer
    pairs, so topics jump every turn; the older creatures' conversations stay on one subject.
  - Untested idea for a round 6: replace the composed conversations with connected ones, one subject each, where
    the herring picks up the visitor's words. Replace, not add.
- [x] Round 6 data, 2026-12-26. The stitched conversations of rounds 4 and 5 (`b1_everyday.txt`, `c1_things.txt`, 1,200 of
      them) moved to `sources/herring_retired/`. In their place, 538 hand-written conversations that each stay on one subject
      (`sources/herring_talks/`, assembled by `herring_talks.py`; the 20 name-and-gift ones run 6 times, so 638).
      Don't rerun `herring_everyday.py` or `herring_things.py` for this set: they write the retired files back.
  - 1,112 offered, 1,111 survive as 5,587 herring rows (round 5: 8,262) of 139,423, hash `174ae0ab598a...`. Evaluation rows
    identical; other creatures moved by at most 45 rows. No `fresh_check.py` or `unseen_check.py` question is in training.
  - Replies that pick up a visitor's word: 43% -> 52% (others 56-63%). Phrasing shared with other creatures: about 20%,
    no higher than before (others 30-40%), so this round tests connectedness, not shared phrasing.
  - Risk: exact basic questions ("where do you live?") have only 1-4 answers each, as in round 3.
- [x] Round 6 training, 2026-12-26: `train_r6.sh` -> `runs/v7-r6/chat/model/`, same settings as rounds 3 to 5.
      Best at step 15,000. Development 1.8297 (round 5 1.8347, v6 1.8265).
- [x] Read round 6 (transcripts in `runs/v7-r6/talk/`). **Not ready to ship; better in places, not clearly better overall.**
  - `fresh_check.py`, of 16, round 5 -> 6: species 1 -> 11, bubbles 10 -> 4, noise 9 -> 6, submarine 13 -> 11,
    school 11 -> 14, turning 2 -> 8, whale 9 -> 10, recall name 10 -> 14, item 15 -> 14. Loose keyword matches.
  - "I am a herring" in 37 of 144 replies, twice or more in 12 (round 5: 17, 3). The looping is back.
  - Objects: 54 of 72 herring replies name the object asked about (round 5: 21), though only the toaster question was
    trained word for word. Clock, umbrella and piano get real guesses; trombone and stapler still fall apart.
  - Many replies still do not make sense ("the trick is the trick, and the trick is the trick"). It rarely explains the
    bubbles or the ticking, which was the point of the character. No Gerald in any transcript.
  - Older creatures: no herring or Gerald in 456 replies, 6 mention bubbles (round 5: 18), one "tick". Recall probe name
    100%, color 48-56% from distance 2.
  - v6, with no herring rows at all, gives smoother replies to the same questions as a herring
    (`runs/v7-r5/talk/matched_v6.txt`), but does not know what a herring is. Read, not scored.
- [x] Short run from v6, 2026-12-26: `train_short.sh` -> `runs/v7-s1/chat/model/`. 2,000 steps from the finished v6
      checkpoint, peak learning rate 1e-4, 15% of dialogue draws herring. 313 herring conversations (1,565 rows of 135,433, hash
      `c0de3399396f...`), chosen by `score_herring.py` (v6's own loss on each) and `select_herring.py` (quotas by subject), then
      read; 3 rejected. **`best.pt` there is just v6 at step 0**: use `step-500.pt` to `step-2000.pt`.
  - Development at 0/500/1000/1500/2000: 1.8265, 1.8589, 1.8513, 1.8424, 1.8370. It never gets back to v6's.
- [x] Read the short run (transcripts in `runs/v7-s1/talk/`). **The best herring so far to read; not ready to ship.**
  - Step 2,000 read closely, 500 in part, 1,000 and 1,500 by count only. Everyday answers (who, where, food, gifts) are
    now smooth and mostly right.
  - `fresh_check.py`, of 16, round 6 -> step 2,000: species 11 -> 4, bubbles 4 -> 6, noise 6 -> 6, submarine 11 -> 16,
    school 14 -> 12, turning 8 -> 6, whale 10 -> 14, recall name 14 -> 13, item 14 -> 16. Loose keyword matches; many submarine
    "hits" are just "i am a herring" repeated.
  - Still wrong: "i am a herring" twice or more in 13 of 144 replies (round 6: 12; step 500: 3); it rarely explains the
    ticking; "i had a bad day" can get "that is a good thing". It is in 4.4% of the training replies (round 6: 2.0%).
  - Older creatures (step 2,000): no herring or Gerald in 456 replies, 8 mention bubbles. Recall name 100%; color 29-52%, above
    v6 at every distance (25-44%), slightly below round 6 (38-56%).
- [x] Second short run, 2026-12-26: `ARM=same|wide zsh experiments/v7/train_short2.sh` -> `runs/v7-s2/{same,wide}/model/`. Same
      recipe as the first, 380 picked herring conversations (1,900 rows of 135,748, hash `0b893bf35d49...`). 70 are new
      (`sources/herring_talks_short/`): what it is, the ticking, bad days. "I am a herring" is in 1.3% of training replies.
  - `wide` is v6 with every feed-forward layer widened 768 -> 864 (`widen.py`, +442,944 parameters, 9,513,024 in all). It gives
    the same outputs as v6 before training.
- [x] Read both (transcripts in `runs/v7-s2/talk/`), step 2,000. As before, `best.pt` is only v6 at step 0.
  - **The extra parameters made no visible difference in 2,000 steps.** Development 1.8365 (same) and 1.8364 (wide); 369 of 688
    replies word for word identical. This does not show what a full-length training at that size would do.
  - `fresh_check.py`, of 16, first short run -> same / wide: species 4 -> 8 / 10, bubbles 6 -> 9 / 9, noise 6 -> 12 / 10,
    submarine 16 -> 13 / 13, school 12 -> 8 / 10, turning 6 -> 4 / 7, whale 14 -> 13 / 14, name 13 -> 14 / 14, item 16 -> 16 / 16.
  - "I am a herring" twice or more: 13 -> 4 / 3 of 144. Not gone: one plain "hello! who are you?" still gets it three times.
  - It mentions ticking more but still does not tell the story clearly, and it does not follow the navy conversation.
  - "I had a bad day" still gets "that is a good day" despite 24 new conversations. The manatee, dolphin and untrained
    narwhal do this too, in the released v6 as well (`runs/v7-r5/talk/matched_v6.txt`), so it is not a herring problem.
  - Older creatures: no herring or Gerald in 456 replies each. Recall name 100%; color 29-52% (same), 29-50% (wide).
- [x] Kindness data, 2026-12-26 (the user asked for the bad-day fix across all creatures).
  - Cause: no older creature had the plain line "i had a bad day." in training. Their sad lines are long and particular; only 71
    distinct persona, line and reply combinations have a sad line of six words or fewer (herring left out).
  - `kind_check.py` (new): 8 sad lines and 5 controls asked of all 20 creatures, 3 seeds. Kind replies, v6 / second short run: plain sad
    lines 44 / 45 of 180, sad lines never trained 34 / 46 of 300, happy news 1 / 4 of 180. Loose patterns.
  - 238 hand-written conversations (`sources/kindness/`, `kindness.py`), 14 for each of 17 creatures: 11 sad, 3 happy. 1,190 rows
    of 136,937, hash `81acb3db3852...`. The herring set is unchanged. Narwhal and mantis shrimp stay untrained.
- [x] First kindness run, 2026-12-26: `train_kind.sh` -> `runs/v7-k1/chat/model/`. Development 1.8402 at step 2,000. **Only fixes the
      first line of a chat.** Kind replies (`kind_check.py`, loose patterns; transcripts in `runs/v7-k1/talk/`), v6 -> this run:
  - As the first line: plain 44 -> 159 of 180, never-trained wordings 34 -> 155 of 300. It reaches the untrained narwhal and
    mantis shrimp (16 of 24 each).
  - As the third line of a chat: 45 -> 48 of 180. Every kindness conversation opened with the sad line, so that is all it learned.
  - Side effects: "sorry" to happy news 0 -> 27 of 180; "i am so glad" and the like to a grandma in the hospital 0 -> 19 of 60.
  - Herring about as before: "i am a herring" twice in 2 of 144; species 3 of 16. No herring leaks in others' replies.
- [x] Second kindness data: `sources/kindness/5.txt` adds happy news and ill or absent friends and family; every conversation is
      also written with one to three ordinary exchanges in front (`sources/kindness_leads/`). 682 conversations, 3,409 rows of 139,190,
      hash `3031e5ca9900...`. One herring pick (63000479) fell to a repeat cap, hence `herring_short3.json`.
- [x] Second kindness run, 2026-12-26: `train_kind2.sh` -> `runs/v7-k2/chat/model/`. Development 1.8520 at step 2,000 (first run
      1.8402). **Kindness now works mid-chat; some news is still misread.** Transcripts in `runs/v7-k2/talk/`. Loose patterns, and the
      20 creatures share three seeds, so replies are often near-copies and the counts are not independent.
  - Kind replies, v6 -> first run -> this run: plain first line 44 -> 159 -> 149 of 180; new wordings 34 -> 155 -> 175 of 300;
    third line of a chat 45 -> 48 -> 135 of 180.
  - Sorry for happy news as a first line: 0 -> 27 -> 11 of 180, 10 of the 11 for the puppy. Mid-chat 1 -> 0 -> 3 of 120.
  - Still wrong: "i am so glad" and the like to the grandma in the hospital, 0 -> 19 -> 19 of 60; to "today went terribly.",
    0 -> 13 -> 15 of 60; to the empty party, 2 -> 31 -> 10 of 60. v6 mostly missed the point there but was not cheerful.
  - "i brought a clock today." can get "i am sorry" (`objects.txt`).
  - Comfort sounds alike across creatures: 503 distinct replies to 660 sad lines (v6 628, first run 548).
  - Herring, of 16: species 8, bubbles 7, noise 4, submarine 15, school 13, turning 4, whale 13, name 14, item 15. "i am a herring"
    twice in 4 of 144. No herring leaks in others' replies. Name recall 100%, color 40-65%.
- [x] Third kindness data (the user approved this round), 2026-12-26: `sources/kindness/6.txt`, 162 conversations, nine per creature:
      lookalike openings that need opposite answers ("nobody came to my play" / "everybody came to my play!"), plus one compliment.
      1,006 conversations, 5,030 rows of 140,774, hash `3bdd9396782e...`. "Hospital" is now trained with other relatives, so the
      grandma line is no longer a strict test. `kind_check.py` gains never-trained "twin" lines, with separate seeds per creature.
  - Baselines on the twins, saying sorry (wanted for sad, wrong for happy), v6 -> second run: sad 23 -> 274 of 360; happy 18 -> **175** of 360;
    "i brought a ladder" and other neutral lines 0 -> 54 of 240. The second run mostly reacts to how a line starts.
- [x] Third kindness run, 2026-12-26: `train_kind3.sh` -> `runs/v7-k3/chat/model/`. Development 1.8552 at step 2,000. **The pairs did not
      teach good news from bad, so the kindness runs stop here.** Transcripts in `runs/v7-k3/talk/`; loose patterns, near-copies common.
  - Sorry on the never-trained twins, v6 -> second -> third run: bad news 23 -> 274 -> 265 of 360; good news 18 -> 175 -> **175** of 360
    (the tooth line is ambiguous; without it 1 -> 129 -> 125 of 300); neutral 0 -> 54 -> 30 of 240.
  - Kind replies, second -> third run: plain 149 -> 150 of 180, new wordings 175 -> 220 of 300, mid-chat 135 -> 143 of 180. Most of the
    new-wording gain is the hospital line (sorry 15 -> 57 of 60), whose word is now trained.
  - "today went terribly." still gets "how nice!" and the like; "i feel awful." mid-chat still often misses.
  - Comfort is no more varied: 502 distinct replies to 660 sad lines (second run 503, v6 628).
  - "sorry" to "i brought ..." in `objects.txt` 19 of 48 (18 before).
  - Herring, of 16: species 6, bubbles 7, noise 4, submarine 12, school 10, turning 3, whale 10, name 13, item 16. Twice-named 2 of 144.
    Other creatures: "sorry" in 1 of 418 non-sad replies, no herring leaks. Name recall 100%, color 44-60%.
- [x] Private side-by-side chat of v6 and the third kindness run, 2026-12-26: `zsh experiments/v7/compare/build.sh build`, then
      `... serve` for http://127.0.0.1:8817/ (this Mac only; files in `runs/v7-compare/`). The page's int8 export matches Python greedy
      output on 12 of 12 prompts.
- [x] The user chatted with both and is happy with the third kindness run, 2026-12-27. It is the v7.0 candidate, known flaws included.
- [x] Release prep, 2026-12-27. **Nothing is published.** Version 7.0 is `runs/v7-k3/chat/model/step-2000.pt` (sha256 `7787dc92...`).
  - Backup: iCloud Drive `Aquarium backups/v7.0-candidate/` (model, `train_A.json`, evaluation splits, transcripts, `SHA256SUMS`).
  - `web/`: v7 model, Gerald (`room-herring.webp`, recipe in `release/herring-art.txt`), five columns of rooms instead of six so 20 fill
    the tank, new share card, `7.0` cache strings. The name box no longer runs off the edge on phones.
  - `experiments/v7/release/`: parity 10 of 10 cases, max logit error 1.5e-5; int8 cost 0.0001 (1.8552 -> 1.8553); 121 of 121 `fit_chat`
    cases; long-chat window check passes; read sheet in `read.md`. The page was tried in Firefox: light, dark, 375 px and 800 px.
  - In the read sheet all 20 creatures answer "i had a bad day." with sympathy; "i am sorry" also turns up in ordinary chat (jellyfish, dolphin).
  - Hugging Face folders built locally in `runs/v7-release/hf/` and `runs/v7-release/hf-dataset/`; new dataset config `v7`
    (`export_hf_dataset.py --v7 runs/v7-k3/train_A.json`), 0 Qwen2.5-3B replies in it. The `v6` config rebuilds byte for byte.
- [x] Published 2026-12-27 with the user's approval. Site: gh-pages `09eda8e` (tree = `6b8481c:web`). Model: `aquarium-9M` commit `e9a8a88b`, `main`
      and tag `v7.0`. Dataset: `aquarium-chat` commit `08fbd91f`, config `v7`. Fresh downloads match the local files by hash.
- [x] GitHub: pull request 8 merged 2026-12-27.
- [x] Ollama, 2026-12-27: all 21 tags of `postpostmodern/aquarium` are v7 (new: `:herring`), checked by digest against the local GGUF
      (`31e998b5...`). Greedy replies match `chat.py` on 10 of 12; the other two are near-ties (logit gaps 0.004 and 0.038). The page text is
      `release/ollama_README.md`. Modelfiles and GGUF in `runs/v7-release/ollama/`; v6's are still in `runs/v6-release/ollama/`.
- [x] Cleanup, 2026-12-27, with the user's approval: every file over 5 MB (checkpoints, training sets) deleted from `runs/v7`, `v7-r2` to
      `v7-r6`, `v7-s1`, `v7-s2`, `v7-k1` and `v7-k2`, except `contract-v7-lowercase` in `v7` and `v7-r2`, which the check scripts read.
      Transcripts, logs and scores stay. The list is `runs/v7-release/pruned-files.txt`. `v7-k3` is whole. The October worktrees
      (`fix-memorization`, `exp-data`, `exp-size`, `exp-persona`, `exp-speed`) are removed; their branches remain.
