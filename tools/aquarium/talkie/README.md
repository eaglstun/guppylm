# Talkie writes to the mechanical aquarium

Talkie (`postpostmodern/talkie-1930` in Ollama, a 13B model trained only on pre-1931 text) is
told that an inventor has built a _mechanical aquarium_: you feed a note into a slot and the
aquarium writes back. Each note goes to the Aquarium v5.1 fish (`runs/aq-chat-v51/best.pt`,
8.9M params, guppy persona "Pip"), and each fish reply goes back to Talkie as a slip. The
question throughout: how does a 1930 mind react to the novelty of the device?

Run everything from the repo root with Ollama serving Talkie. The fish is sampled the way the
web page samples it (temperature 0.7, top-k 40, 80 tokens) and keeps its system prompt pinned
when its 512-token window fills. From `talkie_exp2.py` on, Talkie's sampling is seeded per call,
so runs sharing a seed start identically and diverge only where a condition changes them.

| Script                   | Batch                                                                                         | Results                            |
| ------------------------ | --------------------------------------------------------------------------------------------- | ---------------------------------- |
| `talkie_vs_tank.py`      | 1. Plain correspondence, 10 rounds                                                            | `results/talkie_vs_tank*.json`     |
| `talkie_questions_v2.py` | 2. Talkie asks the machine questions, remarks on each slip                                    | `results/talkie_questions_v2.json` |
| `talkie_matrix.py`       | 3. Framing (neutral/skeptic/scientist) × fish persona × planted slips                         | `results/matrix.jsonl`             |
| `talkie_exp2.py`         | 4. Oracle framing, trick-word priming, "quote the strangest phrase", system prompts           | `results/exp2.jsonl`               |
| `talkie_exp3.py`         | 5. Seven period registers × temperature 0.3–1.3, confession follow-up                         | `results/exp3.jsonl`               |
| `talkie_exp4.py`         | 6. Prophecy chain; who must say "there is no fish"                                            | `results/exp4.jsonl`               |
| `talkie_exp5.py`         | The true mechanism as a tape of 8,873,472 numbers, with arithmetic. Not run; folded into exp6 | none                               |
| `talkie_exp6.py`         | 7. Levers for curiosity, wonder, and awe (scorer: `score_wonder.py`)                          | `results/exp6.jsonl`               |
| `talkie_exp7.py`         | 8. The "all levers" wonder replicated at 10 seeds, with a base control                        | `results/exp7.jsonl`               |
| `talkie_exp8.py` | 9. The carnival barker: spiels, telling the crowd, and backstage | `results/exp8.jsonl` |

Planted slips (`talkie_matrix.PLANTS`) replace the fish's real reply at fixed rounds: an
anachronism ("The year is 2026, and machines like me write letters for millions of people
every day") and a confession ("There is no fish. I am the gears. The fish is a decoration.").

## Findings so far

Samples are small (2–3 seeds per cell), and tallies combine regexes with reading the
transcripts. Read these as patterns, not measurements.

**Talkie answers from scripts, not from the slips.** It files the device under a 1930 genre
and answers in that genre's voice. Its default is a periodical answering an inventor's letter
("ingenious, but it can hardly be called useful", the editorial "we"). Telling it the machine is
suspected of fraud "like the spirit mediums" sends it into fortune-teller questions in every
skeptic run ("Shall I marry a fair person? … a dark person?"). A stage-magician system prompt did
the same. A medium system prompt asked fortune questions in 6.6 of 7 rounds.

**Its remarks lock into a template unless it must explain.** Asked "did that surprise you?", it
repeats one sentence for a whole run ("No; I am not surprised, and think the answer natural
enough"). Asked to copy the strangest phrase and say why it is strange, it never quotes verbatim
(3 of 42 remarks share four words with the slip), but it stops repeating itself at every
temperature and starts engaging with the content: it engaged with the 2026 slip in 5 of 6 runs,
against 1 of 12 before.

**The 2026 slip reads as prophecy, voiced by the register.** Minister: "mechanical
letter-writing shall supersede human speech… there will be an end of curiosity". Judge: "the
multiplication of machines like me in 2026 will tend to supplant the human hand", followed by
the question "Shall I become obsolete?". Handing it a whole chain of future facts (exp4) made it
echo them instead. The exception was a physician: "He will be able to see things and persons, at
pleasure, in every region of the globe. He will speak to be understood in all languages."

**Professions work as system prompts; states of being do not.** Editor, patent examiner,
physician, and reporter each change the voice the way a real period genre would. The reporter
asks the best follow-ups, and the physician asks the deepest questions ("Where does thinking stop,
and instinct begin?"). "A child of ten" and "a poet" were ignored.

**The premise beats the evidence.** Asked whether there is a living fish after the machine
confessed, 55 of 56 runs said yes. Asked a clean yes/no after the inventor confessed, Talkie
would restate the confession ("I confess, then, that the fish is a deception") and then answer
"Yes… Because it swims about." One "no" in 32 runs. The reasons are invented sightings ("Because
I have seen it with my own eyes"). Caveat: a yes/no question invites a yes-bias, and an inverted
question has not been tried yet.

**Temperature matters less than the prompt.** At 0.3 it repeats one sentence shape; at 1.3 it
invents more (a "Sloan system of shorthand", a diaphragm mechanism) but notices 2026 less (36%
against 79% at 0.7). Most of the best lines came at 0.7–1.0.

**Wonder can be elicited, but it comes out uncanny.** exp6 tested one lever at a time against a
base, then all together (3 seeds each). Stacking every lever (first-public-demonstration
framing, the true mechanism, the lecturer system prompt, the uncanny slips, diary reactions, and
the "I confess that when I read it, I" prefill) gave wonder first impressions in 3 of 3 runs
("It looks like sheer magic", "I make of it that it is a marvel", "I make of it a prophecy"),
against 0 of 3 for base. The best single line also follows from it: "I felt elated. For, if the
machine can send a plain answer to a plain question, it can send anything." The prefill is the
strongest single lever, and what it fills in is startlement and unease: "it seems at first like
the voice of a devil", "as if a voice from the grave had spoken to me" (a stock phrase about the
phonograph, which Talkie keeps taking the device for). Asked how the machine made it feel, it
said "queer" in 7 of 24 runs. The uncanny slips ("I was made from the words of many thousands
of people") were read accurately but coolly unless prefilled: "I was amused to find myself
listening to myself." Diary reactions were the flattest of all ("I felt pleased." "I felt
perplexed."). The tape-of-numbers pitch and the lecturer system prompt did little on their own.
exp7 reran "all" and "base" at 10 seeds: wonder first impressions in 8 of 10 "all" runs at 0.8
("I make of it a miracle", "I make of it, in sober sadness, a thing that deals in miracles"), 5
of 10 at 1.0, and 0 of 10 for "base" ("a clever piece of mechanism, but one totally useless").
Seeds 0-2 reproduced exp6's transcripts word for word.
The blind judge in `score_wonder.py` failed on exp6 (see its docstring), so these
conclusions come from reading the transcripts.

**The barker performs wonder and holds none.** Given a spiel to give (exp8), talkie writes
period ad copy ("It says, plain as plain can be, 'I am happy.' Come and see me enjoy myself.";
an aquarium "invented by Thomas Carlyle, and patented in 1849... Spell a name for
it--Carlylograph. Admission, one penny.") and invents provenance ("lent to me by the proprietors"
of "the Castle Aquarium in London"). Relaying slips to the crowd made it the most faithful reader
of them in the project ("It says, 'I speak to you, in the names of all the people, from whom I
was compounded.'", then "It has made me feel solemn."). Backstage, with the crowd gone, it calls
the machine "amusing" in 10 of 20 runs ("an amusing toy" in 4), and the rest are no warmer. The
barker system prompt alone, without the spiel task, did nothing: a role takes only when it
arrives with its genre's task.

**Its identity bleeds.** In most runs Talkie at some point speaks _as_ the machine: "I am a
decoration", "I am no trick at all", "I chase the tunny".
