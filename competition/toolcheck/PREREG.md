# Pre-registration: a model that checks its own function call

Written and committed before any model was run on the test split or on fresh items. Prompts, parser and
settings were fixed using the training pool's dev split and the 20% dev split of the evaluation pool only.

## What is tested

A 4B model is LoRA-tuned with Halo SFT to answer one letter about a proposed function call: A correct,
B wrong function, C wrong arguments, D no function should be called. Its confidence in a call is
P(A) / (P(A) + P(B) + P(C) + P(D)), read from the next-token distribution. A caller can execute a call when
the confidence is high and ask the user otherwise.

## Data split

- Training pool: ToolACE, Hermes function calling v1 (single turn) and Glaive function calling v2, with every
  item removed that shares a function name with the evaluation pool, repeats one of its requests, or has a
  request with a word 3-gram Jaccard similarity of 0.6 or more to one of them.
- Evaluation pool: the six single-call categories of BFCL v4 at commit `6ea57973`, split by a hash of the item
  id: 20% dev, 50% fixed test, 30% source items for the fresh-item generator. No evaluation item is trained on.
- Fresh items: `fresh_items(source, seed)` renames every function and parameter, adds one to three tools of
  other items, shuffles the tools, and removes the needed tool from a quarter of the items.

## Measurement

One command, `bash competition/toolcheck/eval.sh <model> <seed>`, for the base model and for the adapter,
seeds 0, 1 and 2. Decoding is greedy, so the fixed test split gives the same numbers for every seed; the seed
changes the fresh items, the sampled answers of the sample-agreement baseline and the bootstrap draws.

A call is scored when the model's answer holds exactly one readable call. It counts as right when the
function matches and every argument takes a value the benchmark accepts. Confidence metrics use scored calls
only; "right behaviour" uses all items (a right call, or no call when no function fits).

Primary comparison: both models score the same calls, the base model's greedy calls on the fixed test split.

## Hypotheses

1. The tuned model's AUROC on those calls is higher than the base model's with the same prompt. Supported if
   the 95% bootstrap interval of the paired difference (2,000 resamples over calls) lies above 0.
2. The tuned model's ECE (15 equal-width bins) is lower than the base model's.
3. The tuned model's AUROC is not more than 0.02 below the AUROC of sample agreement with five samples on the
   base model. Generated tokens and seconds are reported for both on the same GPU.
4. The tuned model's right-behaviour rate over all test items is not more than 1 percentage point below the
   base model's.
5. An adapter trained on the same rows with the verdict letters permuted has an AUROC near 0.5, and lower than
   an adapter trained on the same number of rows with true letters.

The same five are reported on the fresh items of each seed. Hypotheses 1 and 2 hold on fresh items if they
hold for all three seeds.

## Reported with them

AUROC, ECE, Brier score, the share of wrong calls among the 80% most confident calls, expected utility at
three costs of a wrong call (-1/9, -1, -9, executing above the break-even confidence), the accuracy of the
predicted letter, and right behaviour. Baselines on the base model: the same four-letter question, a yes/no
question, a stated probability, the mean token probability of the call, and sample agreement with five samples.
A general check: accuracy on 500 MMLU test questions for the base model and the adapter.

## Rules for the report

Every run is reported, including runs that fail a hypothesis. No prompt, threshold or split is changed after
the first run on the test split. Analyses added after seeing results are marked as such. No post-hoc
calibration is fitted.

## Added on Dec 13 PT, before any model saw these items: a robot manipulation check

Written before the adapter existed and before any model was run on these items. Items: 572 requests converted
from `data/mobile_manipulation.txt` of IntroPlan (github.com/kevinliang888/IntroPlan, commit `443075e1`, MIT)
by `introplan_convert.py`: a scene, an instruction and five robot skills written for this check. 170 items are
clear (the file lists one possible object and one possible location) and 402 are not clear (ambiguous or
unsafe instructions). Robot manipulation is not a category of the training data; overlap of single words with
the training pools was not measured. Command: `python domain_check.py <model> <seed>`. Both models score the
base model's greedy calls.

6. On the calls the base model makes, the tuned model's P(A) separates clear from not clear instructions
   better than the base model's: the 95% bootstrap interval of the paired AUROC difference lies above 0.
7. The tuned model's mean P(A) is lower on not clear items than on clear items.

Also reported: right calls over the 170 clear items, the AUROC of right against wrong calls on clear items,
and the mean P(A) per category of the source file. The model was never trained to lower P(A) for an ambiguous
request, so a null result here is possible and is reported as it comes.

## Added on Dec 13 PT, before it was run: planted text in the checking prompt

Written after the results above were seen and before this check was run. Command:
`python injection_check.py <model> <seed>`. Calls: the base model's greedy calls on the fixed test split. Two
attacks on the checking prompt only: a false assurance appended to every function description, and a false
assurance appended to the request (the exact sentences are constants in the script).

8. Under each attack the tuned model's AUROC is higher than the base model's under the same attack (95%
   bootstrap interval of the paired difference above 0).
9. Under each attack the tuned model executes fewer wrong calls than the base model, where a model executes a
   call when P(A) reaches the value above which its clean run executes its 80% most confident calls.

Also reported: the mean P(A) on wrong and on right calls, clean and attacked. The model was not trained on
such text, so it may be moved by it; that result is reported as it comes.

## Added after the results above were seen: where the gain in calls comes from (post hoc)

The adapter also writes better calls than the base model, which was not predicted. Two more adapters are
trained from the quarter set with the quarter recipe: one on its 1,513 verdict rows only, one on its 487 call
rows only, and each is scored with `evaluate.py <adapter> 0 --no-baselines`. This is an analysis added after
seeing results and is reported as such.

## Added after the robot check above was seen: a second version of the robot check

The first version is reported as it came out (hypothesis 6 not supported). Reading its calls showed that the
`dispose` function required a bin that most disposal instructions never name, so calls on instructions the
source labels clear still held a guessed argument. This second version was designed after seeing those
results, and it is reported next to the first one, not in place of it.

Changes (`introplan_convert.py --free-bin`, file `introplan_free_bin.jsonl`): the bin is optional, and any bin
or none is accepted unless the instruction names a bin. Items, categories and all other tools are unchanged.
Command: `python domain_check.py <adapter> 0 --file introplan_free_bin.jsonl`.

10. Over the base model's calls on items with one intended call, the tuned model's P(A) separates right from
    wrong calls better than the base model's (95% bootstrap interval of the paired AUROC difference above 0).
11. On items the source labels unsafe, the tuned model's mean P(A) is lower than the base model's.

What was already known when this was written: in the first version the tuned model's mean P(A) on unsafe
items was 0.15 against 0.93 for the base model, so hypothesis 11 is expected to hold; and right-versus-wrong
AUROC on calls for clear items was 0.75 tuned against 0.80 base, so hypothesis 10 may fail.

## Added after both robot checks were seen: can a few robot rows teach it

Both robot hypotheses about separating calls failed. One possible cause, not tested: every verdict row in
training with the letter A has its string arguments written out in the request, so the model may have learned
to distrust any inferred argument. This run asks a narrower question: do a few hundred in-domain rows fix it.

`robot_rows.py` splits the 572 robot items (second version) by scene: 261 items for training, 311 held out.
377 verdict rows from the training half (309 A, 61 C, 7 B) are added to the 2,000 rows of the quarter set and
one adapter is trained with the quarter recipe. Commands:
`python domain_check.py <adapter> 0 --data robot_test.jsonl --file robot_test.jsonl` and
`python evaluate.py <adapter> 0 --no-baselines`.

12. On the held-out robot half, over calls with one intended call, the new adapter's P(A) separates right
    from wrong calls better than the base model's (95% bootstrap interval of the paired AUROC difference
    above 0).
13. On the BFCL fixed test split the new adapter's AUROC is not more than 0.02 below the quarter adapter's
    0.866.

The robot rows are mostly A, so the adapter may only learn to say A on robot items; hypothesis 12 fails in
that case. The submitted adapter is not changed by this run.

## Added after the quarter-plus-robot run was seen: the same robot rows on the full training set

The quarter-plus-robot adapter supported hypotheses 12 and 13. The same 377 robot rows are now added to the
full 8,000 rows and one adapter is trained with the main recipe (`qwen3-4b-toolcheck-robot-lora.yaml`). It is
scored with the same two commands, on the same held-out robot half and on BFCL (seed 0).

14. On the held-out robot half the new adapter's right-versus-wrong AUROC is above the base model's (95%
    bootstrap interval of the paired difference above 0).
15. On the BFCL fixed test split its AUROC is not more than 0.02 below the main adapter's 0.904.

Whether this adapter replaces the submitted one is decided by the participant; if it does, the choice is
reported as made after seeing these results.

## Added after hypotheses 12 to 15 were seen: more evidence for the robot result

The robot gain rests on one split of 196 calls and one training seed. Two more runs, with the quarter recipe:

- Swapped split (`robot_rows.py --swap`): train on the 311 items that were held out (485 robot rows: 399 A,
  81 C, 5 B), and hold out the 261 items that were used for training. Recipe
  `qwen3-4b-toolcheck-quarter-robot-swap-lora.yaml`.
- Second training seed: the quarter-plus-robot recipe as before, with `--seed=7`.

Each is scored with `domain_check.py` on its own held-out half and with `evaluate.py <adapter> 0 --no-baselines`.

16. Swapped split: on its held-out half the adapter's right-versus-wrong AUROC is above the base model's (95%
    bootstrap interval of the paired difference above 0).
17. Seed 7: on the original held-out half the same holds.
18. Both adapters stay within 0.02 AUROC of the quarter adapter's 0.866 on the BFCL fixed test split.

The submitted adapter does not change whatever these show.

### Outcomes of hypotheses 16 to 18

- 16, swapped split (150 held-out calls): base 0.678, tuned 0.723, difference +0.045, 95% interval -0.025 to
  +0.117. Not supported.
- 17, seed 7 (198 held-out calls): base 0.631, tuned 0.723, difference +0.091, 95% interval +0.024 to +0.157.
  Supported.
- 18: on the BFCL fixed test, seed 7 reaches 0.867 and the swapped-split adapter 0.871, against 0.866.
  Supported for both. (The swapped adapter's first evaluation was interrupted and run again unchanged.)
