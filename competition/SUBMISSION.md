# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @chewonc
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen3-4B-Instruct-2507 is LoRA-tuned with Halo SFT to check a proposed tool call and answer one letter: A
correct, B wrong function, C wrong argument, D no call should be made. The probability of A is a confidence
a caller can use to execute the call or ask the user first, at the cost of one pass over the prompt and no
generated tokens. The 8,000 training rows are built from public function-calling data with the base model's
own calls graded against reference calls. All code, recipes and the pre-registered hypotheses are under
`competition/toolcheck`; Halo's own code is unchanged.

## Result

AUROC of the confidence for right against wrong calls on the BFCL v4 fixed test split: 0.714 for the base
model, 0.904 with the adapter (mean of evaluation seeds 0, 1, 2; training seed 42; one NVIDIA A40 48 GB, bf16,
batch size 16; both weights score the same greedy base calls in one job).

- Fixed test, seeds 0 / 1 / 2: 0.717, 0.713, 0.713 to 0.904, 0.904, 0.904
- Fresh items, seeds 0 / 1 / 2: 0.742, 0.747, 0.767 to 0.912, 0.915, 0.926
- Expected calibration error, fixed test: 0.236 to 0.138
- Right behaviour on own calls, fixed test: 0.776 to 0.848
- MMLU, 500 questions: 0.714 to 0.724
- Robot instructions (IntroPlan), right against wrong AUROC: 0.649 to 0.625, no gain

## How to reproduce

```bash
halo launch sft competition/toolcheck/configs/qwen3-4b-toolcheck-lora.yaml -n 1 --seed=42 --max_steps=20 --report_to=none --output_dir=/tmp/toolcheck-run
```

One GPU. Measured on an NVIDIA A40 (48 GB), which `run.hardware` does not list, so that field is empty. The
full training command (without `--max_steps`) takes 63 minutes there; one evaluation
(`bash competition/toolcheck/eval.sh <model> <seed>`) takes about 50 minutes.

## What it builds on

Nothing.

## Limits

Labels are automatic. With the 80% most confident calls executed, 13.3% of them are still wrong. The gain did
not transfer to robot instructions from IntroPlan. One model, single-call requests only. No direct comparison
with the closest prior work, arXiv 2608.10430.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chewonc, 2026-12-13
