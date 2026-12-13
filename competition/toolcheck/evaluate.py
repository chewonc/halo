"""Score one model: how well its confidence separates right function calls from wrong ones.

The model is a base model or a LoRA adapter on one. Items are the fixed test split and the fresh items
generated from the seed. The headline number is the AUROC of the model's P(A) on the base model's greedy
calls of the fixed test split, so a base model and its adapter are compared on the same calls.
"""

import argparse
import json
import math
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

from tc import scoring
from tc.calls import CORRECT, VERDICTS
from tc.metrics import paired_auroc_difference, summarize
from tc.runner import Runner
from tc.variants import fresh_items

EVAL_DATASET = "chewonc/toolcheck-bfcl-eval"


def load_items(data: str, seed: int) -> dict[str, list[dict]]:
    path = Path(data) if Path(data).exists() else Path(hf_hub_download(data, "bfcl.jsonl", repo_type="dataset"))
    with open(path, encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle]
    source = [item for item in items if item["split"] == "fresh_source"]
    return {"test": [item for item in items if item["split"] == "test"], "fresh": fresh_items(source, seed)}


def timed(runner: Runner, function, *args):
    tokens, start = runner.generated_tokens, time.perf_counter()
    value = function(runner, *args)
    cost = {"seconds": round(time.perf_counter() - start, 1), "generated_tokens": runner.generated_tokens - tokens}
    return value, cost


def call_summary(records: list[dict]) -> dict:
    return {
        "items": len(records),
        "right_behaviour": sum(r["right"] for r in records) / len(records),
        "scored_calls": len(scoring.scored(records)),
        "verdicts": {v: sum(r["verdict"] == v for r in records) for v in VERDICTS},
    }


def evaluate_split(runner: Runner, items: list[dict], seed: int, baselines: bool) -> tuple[dict, list[dict]]:
    out, costs = {}, {}
    with runner.base_weights():
        base_calls, costs["propose"] = timed(runner, scoring.propose, items)
        base_probabilities, costs["verdict"] = timed(runner, scoring.verdict_probabilities, items, base_calls)
        index = scoring.scored(base_calls)
        correct = [base_calls[i]["verdict"] == CORRECT for i in index]
        methods = {"verdict_base": [row[0] for row in base_probabilities]}
        if baselines:
            methods["token_probability"] = [math.exp(base_calls[i]["log_probability"]) for i in index]
            methods["binary"], costs["binary"] = timed(runner, scoring.binary_confidence, items, base_calls)
            methods["verbal"], costs["verbal"] = timed(runner, scoring.verbal_confidence, items, base_calls)
            methods["sample_agreement"], costs["sample_agreement"] = timed(
                runner, scoring.sample_agreement, items, base_calls
            )
    out["base_calls"] = call_summary(base_calls)
    rows = [{**base_calls[i], "p_base": base_probabilities[n]} for n, i in enumerate(index)]
    probabilities = base_probabilities
    if runner.adapter_id is not None:
        probabilities, costs["verdict_tuned"] = timed(runner, scoring.verdict_probabilities, items, base_calls)
        methods["verdict_tuned"] = [row[0] for row in probabilities]
        out["tuned_minus_base_auroc"] = paired_auroc_difference(
            methods["verdict_tuned"], methods["verdict_base"], correct, seed
        )
        own_calls, costs["propose_tuned"] = timed(runner, scoring.propose, items)
        own_probabilities = scoring.verdict_probabilities(runner, items, own_calls)
        own_index = scoring.scored(own_calls)
        out["own_calls"] = call_summary(own_calls)
        out["own_calls"]["confidence"] = summarize(
            [row[0] for row in own_probabilities], [own_calls[i]["verdict"] == CORRECT for i in own_index]
        )
        for n, row in enumerate(rows):
            row["p_tuned"] = probabilities[n]
    out["model_on_base_calls"] = summarize([row[0] for row in probabilities], correct)
    labels = [base_calls[i]["verdict"] for i in index]
    out["model_on_base_calls"]["verdict_accuracy"] = sum(
        VERDICTS[max(range(4), key=row.__getitem__)] == label for row, label in zip(probabilities, labels, strict=True)
    ) / max(1, len(labels))
    out["methods_on_base_calls"] = {name: summarize(values, correct) for name, values in methods.items()}
    out["cost"] = costs
    return out, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hub ID of a base model or of a LoRA adapter")
    parser.add_argument("seed", type=int)
    parser.add_argument("--data", default=EVAL_DATASET, help="Hub dataset ID or a local bfcl.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items of each split")
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()

    runner = Runner(args.model, args.batch_size)
    result = {"model": args.model, "base_model": runner.base_id, "seed": args.seed, "splits": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.replace('/', '__')}_seed{args.seed}"
    for split, items in load_items(args.data, args.seed).items():
        result["splits"][split], rows = evaluate_split(runner, items[: args.limit], args.seed, not args.no_baselines)
        with open(args.out / f"{stem}_{split}_calls.jsonl", "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
    result["headline_auroc"] = result["splits"]["test"]["model_on_base_calls"]["auroc"]
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"RESULT model={args.model} seed={args.seed} auroc={result['headline_auroc']:.4f}")


if __name__ == "__main__":
    main()
