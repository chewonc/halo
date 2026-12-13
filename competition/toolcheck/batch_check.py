"""Check that batched runs give the same calls and letter probabilities as one prompt at a time."""

import argparse
import json
from pathlib import Path

from tc.calls import VERDICTS
from tc.prompts import check_messages, propose_messages
from tc.runner import Runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--items", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    with open(args.pool, encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle][: args.items]
    runner = Runner(args.model, 1)
    prompts = [runner.render(propose_messages(i["tools"], i["request"])) for i in items]
    single = [text for text, _ in runner.generate(prompts, 96)]
    checks = [runner.render(check_messages(i["tools"], i["request"], t)) for i, t in zip(items, single, strict=True)]
    single_p = runner.letter_probabilities(checks, VERDICTS)
    runner.batch_size = args.batch_size
    batched = [text for text, _ in runner.generate(prompts, 96)]
    batched_p = runner.letter_probabilities(checks, VERDICTS)
    same = sum(a == b for a, b in zip(single, batched, strict=True))
    gap = max(abs(a - b) for x, y in zip(single_p, batched_p, strict=True) for a, b in zip(x, y, strict=True))
    print(json.dumps({"same_text": same, "of": len(items), "max_probability_gap": gap, "example": single[0][:120]}))


if __name__ == "__main__":
    main()
