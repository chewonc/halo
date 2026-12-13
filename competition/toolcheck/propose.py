"""Let the base model propose a call for every training-pool item and for two rewrites of some of them.

Writes proposals.jsonl: one line per item with the item, the model's text and its verdict against the gold call.
"""

import argparse
import json
from pathlib import Path

from tc import scoring
from tc.runner import Runner
from tc.variants import with_training_variants

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.pool, encoding="utf-8") as handle:
        items = with_training_variants([json.loads(line) for line in handle], args.seed)[: args.limit]
    records = scoring.propose(Runner(args.model, args.batch_size), items)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for item, record in zip(items, records, strict=True):
            handle.write(json.dumps({"item": item, **record}, ensure_ascii=False) + "\n")
    summary = scoring.scored(records)
    print(json.dumps({"items": len(items), "scored_calls": len(summary), "right": sum(r["right"] for r in records)}))


if __name__ == "__main__":
    main()
