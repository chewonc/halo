# Toolcheck: a model that checks its own function call

Work for the White Circle Halo Competition, post-training track. A 4B model is LoRA-tuned with Halo SFT to
answer one letter about a proposed function call (A correct, B wrong function, C wrong arguments, D no
function should be called). P(A) is the confidence a caller uses to execute the call or ask the user first.
[PREREG.md](PREREG.md) holds the hypotheses and the measurement, fixed before the test split was run.

## Files

| Path | What it does |
|---|---|
| `tc/calls.py` | Parses a call written as `[name(param=value)]` and grades it against a gold call |
| `tc/prompts.py` | The fixed prompts for proposing a call and for checking one |
| `tc/pools.py`, `tc/bfcl.py` | Read the training pool and the evaluation pool into one item shape |
| `tc/variants.py` | Rewrites of an item; `fresh_items(source, seed)` generates fresh evaluation items |
| `tc/runner.py`, `tc/scoring.py` | Load a model in the Halo image, write calls, read letter probabilities |
| `tc/metrics.py` | AUROC, ECE, Brier score, risk at coverage, expected utility |
| `prepare_pool.py` | Builds `pool.jsonl` and `bfcl.jsonl` and removes training items that overlap the evaluation |
| `propose.py` | Lets the base model propose a call for each training item and grades it |
| `build_rows.py` | Builds the SFT rows from graded proposals and constructed calls |
| `evaluate.py`, `eval.sh` | The evaluation: one command per model and seed |
| `general_check.py` | Accuracy on 500 MMLU questions, base weights and adapter |
| `tests/` | CPU tests of the grader, the metrics and the rewrites |

## Steps

All commands run in the Halo image from the root of the checkout, except `prepare_pool.py`, which needs
only `datasets`.

```bash
python competition/toolcheck/prepare_pool.py --out <data>
python competition/toolcheck/propose.py <base model> --pool <data>/pool.jsonl --out <data>/proposals.jsonl
python competition/toolcheck/build_rows.py --proposals <data>/proposals.jsonl --out <data>/train.jsonl
halo launch sft competition/toolcheck/configs/<recipe>.yaml -n 1 --report_to=none
bash competition/toolcheck/eval.sh <base model or adapter> <seed>
```

## Sources

| Source | Version | License |
|---|---|---|
| `Team-ACE/ToolACE` | Hub `main`, read 2026-12-13 | Apache-2.0 |
| `NousResearch/hermes-function-calling-v1`, config `func_calling_singleturn` | Hub `main`, read 2026-12-13 | Apache-2.0 |
| `glaiveai/glaive-function-calling-v2` | Hub `main`, read 2026-12-13 | Apache-2.0 |
| Berkeley Function Calling Leaderboard v4, `ShishirPatil/gorilla` | commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | Apache-2.0 |
| `cais/mmlu` (general check only) | Hub `main` | MIT |

The grading rules in `tc/calls.py` follow the leaderboard's AST checker for single calls; the code is written
for this project.
