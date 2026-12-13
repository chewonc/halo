"""General check for regressions: accuracy on 500 MMLU test questions, base weights and adapter in one run."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from tc.calls import VERDICTS
from tc.runner import Runner

QUESTIONS = 500


def prompts_and_answers(runner: Runner) -> tuple[list[str], list[int]]:
    rows = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0).select(range(QUESTIONS))
    prompts = []
    for row in rows:
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(VERDICTS, row["choices"], strict=True))
        content = f"{row['question']}\n{options}\nAnswer with one letter."
        prompts.append(runner.render([{"role": "user", "content": content}]))
    return prompts, [row["answer"] for row in rows]


def accuracy(runner: Runner, prompts: list[str], answers: list[int]) -> float:
    probabilities = runner.letter_probabilities(prompts, VERDICTS)
    return sum(max(range(4), key=row.__getitem__) == answer for row, answer in zip(probabilities, answers, strict=True)) / len(answers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    runner = Runner(args.model, args.batch_size)
    prompts, answers = prompts_and_answers(runner)
    with runner.base_weights():
        result = {"model": args.model, "questions": QUESTIONS, "base_accuracy": accuracy(runner, prompts, answers)}
    if runner.adapter_id is not None:
        result["adapter_accuracy"] = accuracy(runner, prompts, answers)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.model.replace('/', '__')}_mmlu.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
