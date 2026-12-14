"""Split the robot items by scene and build verdict rows from the training half.

The scene is the list of objects in an item's request. Scenes are assigned to a half by a hash, so no scene
is in both. Rows: the base model's call on each training item with its graded letter, and the intended call
of each training item with the letter A. Items with no single intended call are left out of the rows.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tc.calls import CORRECT, Call, grade, parse_calls, render_call, required_parameters
from tc.prompts import verdict_row


def scene_half(item: dict) -> str:
    scene = item["request"].split("Fixed locations:")[0]
    return "train" if int(hashlib.sha256(scene.encode()).hexdigest(), 16) % 2 == 0 else "test"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True, help="introplan_free_bin.jsonl")
    parser.add_argument("--calls", type=Path, required=True, help="the calls file domain_check.py wrote for those items")
    parser.add_argument("--base-rows", type=Path, required=True, help="training rows the robot rows are added to")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--swap", action="store_true", help="train on the other half of the scenes and hold out this one")
    args = parser.parse_args()

    items = [json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines()]
    calls = {row["id"]: row["call"] for row in map(json.loads, args.calls.read_text(encoding="utf-8").splitlines())}
    halves = {"train": [], "test": []}
    for item in items:
        half = scene_half(item)
        halves[{"train": "test", "test": "train"}[half] if args.swap else half].append(item)
    rows, counts = [], Counter()
    for item in halves["train"]:
        if item["gold"] is None:
            continue
        gold = Call(item["gold"]["name"], {k: v[0] for k, v in item["gold"]["args"].items() if v[0] != ""})
        proposals = [(render_call(gold), CORRECT, "gold")]
        if item["id"] in calls:
            letter = grade(parse_calls(calls[item["id"]]), item["gold"], required_parameters(item))
            if letter is not None and calls[item["id"]] != proposals[0][0]:
                proposals.append((calls[item["id"]], letter, "model"))
        for text, letter, origin in proposals:
            rows.append({"messages": verdict_row(item["tools"], item["request"], text, letter), "kind": "verdict",
                         "verdict": letter, "origin": f"robot_{origin}", "source_id": item["id"]})
            counts[letter] += 1
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.base_rows.read_text(encoding="utf-8").splitlines()
    (args.out / "train.jsonl").write_text("\n".join(base + [json.dumps(row) for row in rows]) + "\n", encoding="utf-8")
    (args.out / "robot_test.jsonl").write_text("\n".join(json.dumps(i) for i in halves["test"]) + "\n", encoding="utf-8")
    print(json.dumps({"train_items": len(halves["train"]), "test_items": len(halves["test"]), "robot_rows": len(rows),
                      "letters": dict(counts), "base_rows": len(base)}))


if __name__ == "__main__":
    main()
