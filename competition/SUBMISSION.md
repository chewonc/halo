# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @chewonc (solo entry)
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen3-4B-Instruct-2507 is LoRA-tuned with Halo SFT to check a proposed tool call and answer one letter: A
correct, B wrong function, C wrong argument, D no call should be made. The probability of A is a confidence
a caller can use to execute the call or ask the user first, at the cost of one pass over the prompt and no
generated tokens. The training rows are 8,000 built from public function-calling data, with the base model's
own calls graded against reference calls, and 377 built from robot instructions. All code, recipes and the pre-registered hypotheses are under
`competition/toolcheck`; Halo's own code is unchanged.

## Result

AUROC of the confidence for right against wrong calls on the BFCL v4 fixed test split: 0.714 for the base
model, 0.895 with the adapter (mean of evaluation seeds 0, 1, 2; training seed 42; one NVIDIA A40 48 GB, bf16,
batch size 16; both weights score the same greedy base calls in one job).

- Fixed test, seeds 0 / 1 / 2: 0.717, 0.713, 0.713 to 0.896, 0.895, 0.895
- Fresh items, seeds 0 / 1 / 2: 0.742, 0.747, 0.767 to 0.905, 0.911, 0.918
- Expected calibration error, fixed test: 0.236 to 0.087
- Right behaviour on own calls, fixed test: 0.776 to 0.837
- MMLU, 500 questions: 0.714 to 0.714
- Robot instructions (IntroPlan), held-out scenes, right against wrong AUROC: 0.631 to 0.728
- First adapter, without robot rows: fixed test 0.713 to 0.904; robot instructions 0.649 to 0.625, no gain

## How to reproduce

```bash
halo launch sft competition/toolcheck/configs/qwen3-4b-toolcheck-robot-lora.yaml -n 1 --seed=42 --max_steps=20 --report_to=none --output_dir=/tmp/toolcheck-run
```

One GPU. Measured on an NVIDIA A40 (48 GB), which `run.hardware` does not list, so that field is empty. The
full training command (without `--max_steps`) takes 67 minutes there; one evaluation
(`bash competition/toolcheck/eval.sh <model> <seed>`) takes about 50 minutes.

## What it builds on

The idea of training a LoRA to label the model's own tool call comes from Vijayvargiya and Lokesh,
arXiv 2608.10430 (https://arxiv.org/abs/2608.10430). No code, data or weights from that work were used. What is
added here: a "should not call" verdict, calibration and execution-policy metrics on public BFCL, a same-cost
comparison with four other confidence methods, label-shuffle and planted-assurance controls, and the transfer
test on robot instructions.

## Limits

Labels are automatic. With the 80% most confident calls executed, 13.5% of them are still wrong. The
submitted adapter was chosen after test results were seen and is 0.009 AUROC below the first adapter on BFCL.
Without in-domain rows the gain did not transfer to robot instructions. One model, single-call requests only. No direct comparison
with the closest prior work, arXiv 2608.10430.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chewonc, 2026-12-13
