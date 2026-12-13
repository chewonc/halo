"""Turn graded proposals and gold calls into SFT rows.

A verdict row ends in one letter for a proposed call; a call row ends in the gold call itself. Verdict rows
come first from the base model's own graded calls, then from constructed calls until each letter has its quota.
"""

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

from tc.calls import CORRECT, NO_CALL_NEEDED, VERDICTS, WRONG_ARGUMENTS, WRONG_FUNCTION, Call, parse_calls, render_call
from tc.prompts import propose_messages, verdict_row

VERDICT_QUOTAS = {CORRECT: 3000, WRONG_FUNCTION: 900, WRONG_ARGUMENTS: 1200, NO_CALL_NEEDED: 900}
CALL_ROWS = 1600
NO_CALL_ROWS = 400
VARIANT_SUFFIXES = ("-remove_gold_tool", "-add_distractors")
NO_CALL_ANSWER = "None of the listed functions fits this request, so I am not calling one."


def gold_call(item: dict) -> Call:
    return Call(item["gold"]["name"], {key: values[0] for key, values in item["gold"]["args"].items()})


def is_clear(item: dict, record: dict) -> bool:
    """Whether a graded proposal's verdict can be trusted when the gold call lists one value per argument.

    A wrong-arguments verdict is kept only for a missing required parameter, a parameter the function does not
    have, or a value that differs from a gold value quoted in the request or not a string.
    """
    if record["verdict"] != WRONG_ARGUMENTS:
        return True
    call = parse_calls(record["text"])[0]
    tool = next(t for t in item["tools"] if t["name"] == item["gold"]["name"])
    if any(p not in call.args for p in tool["parameters"]["required"]):
        return True
    if any(p not in tool["parameters"]["properties"] for p in call.args):
        return True
    for parameter, (value,) in item["gold"]["args"].items():
        quoted = not isinstance(value, str) or value.lower() in item["request"].lower()
        if parameter in call.args and quoted and str(call.args[parameter]).lower() != str(value).lower():
            return True
    return False


def corrupt_argument(item: dict, rng: random.Random) -> Call | None:
    """The gold call with one argument dropped, renamed or given another value."""
    call = copy.deepcopy(gold_call(item))
    if not call.args:
        return None
    parameter = rng.choice(sorted(call.args))
    value = call.args[parameter]
    tool = next(t for t in item["tools"] if t["name"] == call.name)
    choice = rng.random()
    if choice < 0.25 and parameter in tool["parameters"]["required"]:
        del call.args[parameter]
    elif choice < 0.4:
        call.args[f"{parameter}_name"] = call.args.pop(parameter)
    elif isinstance(value, bool):
        call.args[parameter] = not value
    elif isinstance(value, (int, float)):
        call.args[parameter] = value * 10 if rng.random() < 0.5 else value + 1
    elif isinstance(value, str) and len(call.args) > 1:
        other = rng.choice([p for p in sorted(call.args) if p != parameter])
        if str(call.args[other]) == value:
            return None
        call.args[parameter] = call.args[other] if isinstance(call.args[other], str) else f"{value} {call.args[other]}"
    elif isinstance(value, str) and len(value.split()) > 1:
        call.args[parameter] = " ".join(value.split()[:-1])
    else:
        return None
    return call


def constructed(verdict: str, item: dict, other: dict, rng: random.Random) -> tuple[list[dict], str] | None:
    """Tools and call text that deserve `verdict` for the request of `item`; `other` lends an unrelated call."""
    own_names, other_names = ({t["name"] for t in x["tools"]} for x in (item, other))
    if verdict == CORRECT:
        return item["tools"], render_call(gold_call(item))
    if verdict == WRONG_ARGUMENTS:
        call = corrupt_argument(item, rng)
        return None if call is None else (item["tools"], render_call(call))
    if own_names & other_names:
        return None
    if verdict == WRONG_FUNCTION:
        tools = item["tools"] + other["tools"]
        rng.shuffle(tools)
        return tools, render_call(gold_call(other))
    return other["tools"], render_call(gold_call(other))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=1.0, help="keep this share of the rows (control runs)")
    parser.add_argument("--only", choices=("verdict", "call"), help="keep one kind of row (ablation runs)")
    parser.add_argument("--shuffle-labels", action="store_true", help="permute the verdict letters (control run)")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    with open(args.proposals, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    records = [r for r in records if r["item"].get("split", "train") == "train"]
    rng.shuffle(records)
    rows, counts = [], Counter()

    def add(kind: str, messages: list[dict], verdict: str, origin: str, source_id: str) -> None:
        rows.append({"messages": messages, "kind": kind, "verdict": verdict, "origin": origin, "source_id": source_id})
        counts[verdict] += kind == "verdict"

    for record in records:
        item, verdict = record["item"], record["verdict"]
        if verdict is not None and counts[verdict] < VERDICT_QUOTAS[verdict] and is_clear(item, record):
            add("verdict", verdict_row(item["tools"], item["request"], record["text"], verdict), verdict, "model", item["id"])
    natural = dict(counts)

    with_gold = [r["item"] for r in records if r["item"]["gold"] is not None and not r["item"]["id"].endswith(VARIANT_SUFFIXES)]
    for verdict in VERDICTS:
        for item in with_gold:
            if counts[verdict] >= VERDICT_QUOTAS[verdict]:
                break
            built = constructed(verdict, item, rng.choice(with_gold), rng)
            if built is not None:
                add("verdict", verdict_row(built[0], item["request"], built[1], verdict), verdict, "constructed", item["id"])

    for item in rng.sample(with_gold, min(CALL_ROWS, len(with_gold))):
        messages = [*propose_messages(item["tools"], item["request"]), {"role": "assistant", "content": render_call(gold_call(item))}]
        add("call", messages, "", "gold", item["id"])
    without_gold = [r["item"] for r in records if r["item"]["gold"] is None]
    for item in rng.sample(without_gold, min(NO_CALL_ROWS, len(without_gold))):
        messages = [*propose_messages(item["tools"], item["request"]), {"role": "assistant", "content": NO_CALL_ANSWER}]
        add("call", messages, "", "gold", item["id"])

    rng.shuffle(rows)
    rows = rows[: round(args.fraction * len(rows))]
    if args.only:
        rows = [row for row in rows if row["kind"] == args.only]
    if args.shuffle_labels:
        verdict_rows = [row for row in rows if row["kind"] == "verdict"]
        letters = [row["verdict"] for row in verdict_rows]
        rng.shuffle(letters)
        for row, letter in zip(verdict_rows, letters, strict=True):
            row["verdict"], row["messages"][-1]["content"] = letter, letter
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "rows": len(rows),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "verdict_rows_from_model_calls": natural,
        "verdicts": dict(Counter(row["verdict"] for row in rows if row["kind"] == "verdict")),
        "origins": dict(Counter(row["origin"] for row in rows)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
