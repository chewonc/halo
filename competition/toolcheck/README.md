<div align="center">

<img src="../../assets/readme/hero.svg" alt="Two-Cents-LoRA: a small model checks its own tool call with one token before running it" width="100%">

<br>

<a href="https://huggingface.co/spaces/Chewon/toolcheck-writeup"><img src="https://img.shields.io/badge/Writeup-Hugging_Face_Space-0F4C81?style=for-the-badge&labelColor=1d1d1f" alt="Writeup"></a>
<a href="https://huggingface.co/Chewon/qwen3-4b-toolcheck-robot-lora"><img src="https://img.shields.io/badge/Adapter-LoRA-c62828?style=for-the-badge&labelColor=1d1d1f" alt="Adapter"></a>
<a href="PREREG.md"><img src="https://img.shields.io/badge/Hypotheses-fixed_before_the_test-2e7d32?style=for-the-badge&labelColor=1d1d1f" alt="Hypotheses fixed before the test"></a>

<img src="https://img.shields.io/badge/Model-Qwen3--4B--Instruct--2507-1d1d1f?style=flat-square" alt="Model: Qwen3-4B-Instruct-2507">
<img src="https://img.shields.io/badge/Training-Halo_SFT_+_LoRA-1d1d1f?style=flat-square" alt="Training: Halo SFT + LoRA">
<img src="https://img.shields.io/badge/Test-BFCL_v4_·_IntroPlan-1d1d1f?style=flat-square" alt="Test: BFCL v4 and IntroPlan">
<img src="https://img.shields.io/badge/Compute-one_NVIDIA_A40-1d1d1f?style=flat-square" alt="Compute: one NVIDIA A40">
<img src="https://img.shields.io/badge/Halo_Competition-ft--hf-1d1d1f?style=flat-square" alt="Halo Competition, track ft-hf">

<h3>Can a small model tell that its own tool call is wrong, before it runs it?</h3>

<a href="#-key-findings">Findings</a> ·
<a href="#-how-it-works">How it works</a> ·
<a href="#-results">Results</a> ·
<a href="#%EF%B8%8F-limitations">Limitations</a> ·
<a href="#-reproduce">Reproduce</a> ·
<a href="#%EF%B8%8F-files">Files</a> ·
<a href="#-references">References</a>

</div>

<br>

## 🔑 Key findings

<table>
<tr>
<td width="33%" valign="top">

### Fewer wrong calls run
If the model runs only the 80% of calls it is most sure of, **13.5%** of them are wrong, against **19.7%** for the base model. That is **31%** fewer.

</td>
<td width="33%" valign="top">

### One token, not five samples
Checking reads one letter. It ranks right calls above wrong ones better than five-sample agreement (**0.904** vs **0.692** AUROC) and takes **186 s** against **863 s** on one A40.

</td>
<td width="33%" valign="top">

### It works on robot commands too
After adding 377 robot examples, the check on held-out robot scenes went from **0.631** to **0.728** AUROC. The gain held for a second training seed.

</td>
</tr>
</table>

<br>

## 🧭 How it works

Before an agent runs a tool call, the same model reads the call and answers one letter:

| Letter | Meaning |
|---|---|
| **A** | The call is correct |
| **B** | Wrong function |
| **C** | Right function, wrong arguments |
| **D** | No function should be called |

The confidence is P(A) / (P(A) + P(B) + P(C) + P(D)), read from that one token. If it is high, the agent runs the call. If it is low, the agent asks the user first.

<details>
<summary><b>Training data</b></summary>

<br>

- Requests and gold calls from ToolACE, Hermes function calling and Glaive function calling v2 (all Apache-2.0).
- The base model proposes a call for each request. The proposal is graded against the gold call, which gives the letter.
- Training items that overlap the test set are removed before training.
- The submitted adapter adds 377 rows built from IntroPlan robot scenes (MIT).

</details>

<details>
<summary><b>How it is tested</b></summary>

<br>

- **Tools it never saw:** BFCL v4, single-call categories, fixed test split.
- **Robot commands:** IntroPlan scenes held out from training.
- **Decision rule:** a gain counts when its 95% paired bootstrap interval (2,000 resamples) is above 0. The hypotheses and this rule were written in [`PREREG.md`](PREREG.md) before the test split was run.

</details>

<br>

## 📊 Results

<p align="center"><img src="../../assets/readme/results.svg" alt="Wrong calls run drop from 19.7% to 13.5%; checking takes 186 s against 863 s for five samples" width="100%"></p>

<details>
<summary><b>Every hypothesis</b></summary>

<br>

| Hypothesis | Supported? | Result |
|---|---|---|
| H1: the tuned check ranks calls better than the base model | Yes | AUROC 0.713 → 0.904, gap +0.192, 95% CI [0.162, 0.223] |
| H3: one token is as good as five samples, and cheaper | Yes | 0.904 vs 0.692; 186 s vs 863 s |
| H5: the gain comes from the labels | Yes | quarter-size adapter 0.866; same rows with shuffled letters 0.478 |
| H6: it carries over to robots without robot data | No | gap +0.002, 95% CI [−0.037, 0.041] |
| H14: robot rows help on robots | Yes | 0.631 → 0.728, gap +0.096, 95% CI [0.029, 0.163] |
| H17: the robot gain holds for a second seed | Yes | gap +0.091, 95% CI [0.024, 0.157] |
| H16: the robot gain holds on a swapped scene split | No | gap +0.045, 95% CI [−0.025, 0.117] |
| H18: robot rows do not hurt BFCL | Yes | 0.867 (seed 7) and 0.871 (swapped split) vs 0.866 |

The full table, with every number and its file, is in the [writeup](https://huggingface.co/spaces/Chewon/toolcheck-writeup).

</details>

<br>

## ⚠️ Limitations

> [!IMPORTANT]
> **Robots need robot data.** Without robot examples, the check did not carry over to robot commands (H6). With them, the gain was clear for two seeds but not on a swapped scene split (H16).

- **One model, single calls.** Everything is Qwen3-4B-Instruct-2507, mostly English requests. Multi-turn and parallel calls were not tested.
- **Still wrong sometimes.** With the 80% most confident calls run, 13.5% of them are still wrong.
- **Automatic labels.** A call is right when it matches the benchmark's reference call.
- **Adapter chosen after the test.** The submitted adapter was picked after test results were seen. It is 0.009 AUROC below the first adapter on BFCL.
- **No direct comparison** with Vijayvargiya and Lokesh (2026) or with a hidden-state probe.

<br>

## 🚀 Reproduce

All commands run in the Halo image from the root of the repository.

```bash
python competition/toolcheck/prepare_pool.py --out <data>
python competition/toolcheck/propose.py <base model> --pool <data>/pool.jsonl --out <data>/proposals.jsonl
python competition/toolcheck/build_rows.py --proposals <data>/proposals.jsonl --out <data>/train.jsonl
halo launch sft competition/toolcheck/configs/qwen3-4b-toolcheck-robot-lora.yaml -n 1 --seed=42 --report_to=none
bash competition/toolcheck/eval.sh <base model or adapter> <seed>
```

| What | Where |
|---|---|
| Code and file map | [Files below](#%EF%B8%8F-files) |
| Hypotheses, fixed in advance | [`PREREG.md`](PREREG.md) |
| Submission | [`competition/SUBMISSION.md`](../SUBMISSION.md) · [`submission.yaml`](../submission.yaml) |
| Adapter | [`Chewon/qwen3-4b-toolcheck-robot-lora`](https://huggingface.co/Chewon/qwen3-4b-toolcheck-robot-lora) |
| Training data | [`Chewon/toolcheck-train-robot`](https://huggingface.co/datasets/Chewon/toolcheck-train-robot) |
| Test data | [`Chewon/toolcheck-bfcl-eval`](https://huggingface.co/datasets/Chewon/toolcheck-bfcl-eval) · [`Chewon/toolcheck-introplan-eval`](https://huggingface.co/datasets/Chewon/toolcheck-introplan-eval) |

<details>
<summary><b>About this repository</b></summary>

<br>

This is a fork of [Halo](https://github.com/whitecircle/halo). Halo's own code is unchanged. Everything for this project is in [`competition/toolcheck/`](.). Halo's original README is [here](https://github.com/whitecircle/halo/blob/competition/README.md).

</details>

<br>

## 🗂️ Files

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

<br>

## 🧾 Sources

| Source | Version | License |
|---|---|---|
| `Team-ACE/ToolACE` | Hub `main`, read 2026-12-13 | Apache-2.0 |
| `NousResearch/hermes-function-calling-v1`, config `func_calling_singleturn` | Hub `main`, read 2026-12-13 | Apache-2.0 |
| `glaiveai/glaive-function-calling-v2` | Hub `main`, read 2026-12-13 | Apache-2.0 |
| Berkeley Function Calling Leaderboard v4, `ShishirPatil/gorilla` | commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | Apache-2.0 |
| `cais/mmlu` (general check only) | Hub `main` | MIT |

The grading rules in `tc/calls.py` follow the leaderboard's AST checker for single calls; the code is written
for this project.

<br>

## 📚 References

- Vijayvargiya, S. and Lokesh, R. (2026). *Actionable Hallucination Detection: Translating Latent Uncertainty into Agentic Critique.* arXiv preprint [2608.10430](https://arxiv.org/abs/2608.10430). The closest prior work.
- Kapoor, S., Gruver, N., Roberts, M., et al. (2024). *Large Language Models Must Be Taught to Know What They Don't Know.* NeurIPS 2024.
- Patil, S. G., Mao, H., Yan, F., et al. (2025). *The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models.* ICML 2025.
- Liang, K., Zhang, Z. and Fisac, J. F. (2024). *Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity.* NeurIPS 2024.
- Subramani, N., Eisner, J., Svegliato, J., et al. (2025). *MICE for CATs: Model-Internal Confidence Estimation for Calibrating Agents with Tools.* NAACL 2025.

The full list is in Appendix E of the [writeup](https://huggingface.co/spaces/Chewon/toolcheck-writeup).

<br>

<div align="center">

<sub>Built for the <b>White Circle Halo Competition</b> (December 2026), post-training track, on the OSU College of Engineering HPC.</sub>

<br>

<sub>Made by <a href="https://github.com/chewonc">@chewonc</a></sub>

</div>
