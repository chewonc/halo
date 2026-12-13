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
