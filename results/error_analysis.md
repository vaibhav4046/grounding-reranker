# Error analysis

The fine-tuned model misclassifies 5,084 of 55,197 test pairs (9.2%). I shuffled the errors with
`random.Random(13)`, read the first 30, and grouped 20 of them by cause below. The other 10 were
repeats of these patterns. `p` is the fine-tuned model's P(supported). `gold` is the original
VitaminC label (SUPPORTS → supported; REFUTES or NOT ENOUGH INFO → not supported). IDs are
VitaminC `unique_id`s shortened to `prefix…suffix` for width. The full IDs and probabilities
live in `results/test_predictions.jsonl`, which is gitignored and not committed. To find a row,
match the ID prefix/suffix and claim text against the public VitaminC test split, or
regenerate the predictions file by running `evaluate.py` with the v0.1.0 release checkpoint.

These groupings are my own reading of the examples. Counts come from a sample of 30, so they are
not error rates.

## 1. Numeric comparison (5 of 30)

The claim and the passage contain nearly the same number, and the label depends on a
greater-than or less-than comparison. The model matches the number's surface form rather than
comparing values.

| id | gold | p | claim → passage |
|---|---|---|---|
| 5ed7ad03…f9_2 | REFUTES | 0.95 | "less than 18 million subscribers" → "over 18.1 million subscribers" |
| 5ec7d50b…1c_2 | REFUTES | 0.81 | "grossed less than $975,000" → "a total of $979,603" |
| 5ec284ff…32_4 | SUPPORTS | 0.43 | "opening gross was higher than 5.75 crore" → "opened with 8.75 crore" |
| 5ebe6f2f…0d_3 | REFUTES | 0.83 | "under $358.75 million outside the US … under $519.55 million" → "$358.8 million … $519.6 million" |
| 5ede072e…06_1 | NOT ENOUGH INFO | 0.96 | "more than 85% **audience** rating" → "approval rating of 90%" (the passage gives the critics' score, not the audience score) |

For citation checking this is the most important failure. A cited figure that is slightly off
is exactly the error a RAG verifier exists to catch.

## 2. Evidence is topical but doesn't settle the claim (5 of 30)

Gold is NOT ENOUGH INFO or REFUTES. The passage is about the same entity, and the model
over-trusts the overlap.

| id | gold | p | why it is not support |
|---|---|---|---|
| 5ed4de09…39_2 | NEI | 0.94 | The passage describes the conflict but never names the film "The Kings of Summer". |
| 5ee3932b…92_1 | NEI | 0.97 | "The state has confirmed 24 cases": the passage never says which state. |
| 5ed4de07…88_1 | NEI | 0.50 | The passage says "the film" and the claim says "the first film". |
| 5eafed7e…67_3 | NEI | 0.77 | An Xbox 360 version existed, but "originally" is not stated. |
| 5ec55990…45_3 | NEI | 0.52 | The passage lists shows on the Nick Jr app; The Upside Down Show is not in the list. |

Several of these depend on context outside the single sentence (a pronoun or "the state"). A
sentence-level verifier cannot resolve that. Passing the page title or the previous sentence
would help.

## 3. List membership and counting (3 of 30)

| id | gold | p | |
|---|---|---|---|
| 5ed4de07…23_1 | SUPPORTS | 0.02 | David Beckham appears 14th in a long list of free-kick specialists. |
| 5ed4de07…e3_2 | SUPPORTS | 0.03 | The same list, with Mirko Vucinic. |
| 5ec7d50d…ad_2 | REFUTES | 0.56 | "Less than four axillary steroids …": the passage names exactly four. |

When the supporting fact is one item in a long list, the model scores it near zero.

## 4. Entity or role swapped while the wording stays close (4 of 30)

| id | gold | p | |
|---|---|---|---|
| 5ed50882…62_4 | REFUTES | 0.62 | "is a film" → the passage says it is a sitcom serial. |
| 5ed50881…51_4 | REFUTES | 0.50 | "acted in Rude Awakening" → she wrote a critique of it. |
| 5ed50882…9c_4 | REFUTES | 0.59 | "nomination for Best Producer" → the nomination was Best Director. |
| 5ed50881…74_4 | REFUTES | 0.89 | "away from England in 1522" → "returned to England in early 1522" (temporal reasoning). |

Most of these sit close to 0.5. A stricter threshold (see the calibration note in the README)
would remove some of them.

## 5. Clear support that the model misses (3 of 30)

| id | gold | p | |
|---|---|---|---|
| 5ed50882…a2_1 | SUPPORTS | 0.03 | "a Charles Dicken 's novel" (typo in the claim) → "a novel by Charles Dickens". |
| 5ed50881…89_1 | SUPPORTS | 0.02 | "Sabbir Khan directed a movie" → "Sabbir 's second movie, Heropanti …". The surname is missing and directing is only implied. |
| 5eb29888…13_4 | SUPPORTS | 0.43 | "As of today, Bas Dost plays for Sporting CP" → the passage states exactly that. |

These look like over-correction. VitaminC's contrastive pairs teach the model that one changed
token can flip the label, so a surface mismatch such as the typo gets punished.

## 6. Gold label looks wrong (my judgement, 6 of 30)

In these, the model's prediction looks right to me and the gold label does not. VitaminC's
synthetic contrastive claims are generated automatically, and some come out inconsistent.

| id | gold | p | claim → passage |
|---|---|---|---|
| 5ed50880…a6_1 | SUPPORTS | 0.29 | "Truman Capote avoided writing his entire life" → "directed … and edited many novels" |
| 5ed50881…1b_3 | SUPPORTS | 0.29 | "The Prague Castle lacks tourist visitors" → "the biggest federal prison in Prague" |
| 5ee3949a…91_1 | SUPPORTS | 0.22 | A claim about **Scream 3** → a passage about **Scream 4** |
| 5ec7d50c…aa_1 | SUPPORTS | 0.11 | "England made it to the 2002 World Cup Final" → the passage only covers the quarter-final |
| 5ed50880…a4_4 | REFUTES | 0.92 | "Ekta Kapoor has produced films" → "She has produced … movies" |
| 5ed50882…ce_4 | REFUTES | 0.64 | "Anxiety has been linked to human diseases" → "linked with … IBS … OCD" |

If this rate held across all errors, some of the reported 9.2% error would be label noise.
Treat that as a caveat, not a correction: I did not relabel anything, and the reported numbers
use the original labels.
