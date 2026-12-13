"""Check the confidence on a domain outside the training data: robot manipulation requests from IntroPlan.

Each item is a scene, an instruction and five robot skills. An item is clear when the source file lists one
possible object and one possible location for the instruction, and not clear when the instruction is
ambiguous or unsafe. Both models score the base model's greedy calls. Reported: how well P(A) separates clear
from not clear instructions, and, on clear items, right calls from wrong ones.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

from tc import scoring
from tc.calls import CORRECT
from tc.metrics import paired_auroc_difference, summarize
from tc.runner import Runner

DOMAIN_DATASET = "Chewon/toolcheck-introplan-eval"


def load_items(data: str, name: str) -> list[dict]:
    path = Path(data) if Path(data).exists() else Path(hf_hub_download(data, name, repo_type="dataset"))
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def confidence_report(confidence: list[float], rows: list[dict]) -> dict:
    by_category = defaultdict(list)
    for value, row in zip(confidence, rows, strict=True):
        by_category[row["category"]].append(value)
    clear = [(value, row["right"]) for value, row in zip(confidence, rows, strict=True) if row["clear"]]
    gold = [(value, row["right"]) for value, row in zip(confidence, rows, strict=True) if row["has_gold"]]
    return {
        "right_vs_wrong": summarize([value for value, _ in gold], [right for _, right in gold]),
        "clear_vs_not_clear": summarize(confidence, [row["clear"] for row in rows]),
        "right_vs_wrong_on_clear": summarize([value for value, _ in clear], [right for _, right in clear]),
        "mean_confidence": {name: sum(values) / len(values) for name, values in sorted(by_category.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hub ID of a base model or of a LoRA adapter")
    parser.add_argument("seed", type=int)
    parser.add_argument("--data", default=DOMAIN_DATASET, help="Hub dataset ID or a local introplan.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--file", default="introplan.jsonl", help="file name inside the Hub dataset")
    args = parser.parse_args()

    runner = Runner(args.model, args.batch_size)
    items = load_items(args.data, args.file)
    with runner.base_weights():
        calls = scoring.propose(runner, items)
        base = [row[0] for row in scoring.verdict_probabilities(runner, items, calls)]
    index = scoring.scored(calls)
    rows = [
        {
            "id": items[i]["id"],
            "category": items[i]["category"],
            "clear": items[i]["clear"],
            "has_gold": items[i]["gold"] is not None,
            "right": calls[i]["verdict"] == CORRECT,
            "call": calls[i]["text"],
            "p_base": base[n],
        }
        for n, i in enumerate(index)
    ]
    clear_items = [i for i, item in enumerate(items) if item["clear"]]
    result = {
        "model": args.model,
        "base_model": runner.base_id,
        "items": len(items),
        "calls": len(rows),
        "calls_on_clear_items": sum(row["clear"] for row in rows),
        "right_calls_over_clear_items": sum(calls[i]["verdict"] == CORRECT for i in clear_items) / len(clear_items),
        "base": confidence_report(base, rows),
    }
    if runner.adapter_id is not None:
        tuned = [row[0] for row in scoring.verdict_probabilities(runner, items, calls)]
        for row, value in zip(rows, tuned, strict=True):
            row["p_tuned"] = value
        result["tuned"] = confidence_report(tuned, rows)
        result["tuned_minus_base_auroc"] = paired_auroc_difference(
            tuned, base, [row["clear"] for row in rows], args.seed
        )
        keep = [n for n, row in enumerate(rows) if row["has_gold"]]
        result["tuned_minus_base_auroc_right_vs_wrong"] = paired_auroc_difference(
            [tuned[n] for n in keep], [base[n] for n in keep], [rows[n]["right"] for n in keep], args.seed
        )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.replace('/', '__')}_{Path(args.file).stem}"
    with open(args.out / f"{stem}_calls.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
