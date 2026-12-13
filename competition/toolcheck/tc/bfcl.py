"""Evaluation pool: the single-call categories of the Berkeley Function Calling Leaderboard v4.

Read from a pinned commit of ShishirPatil/gorilla (Apache-2.0) into the item shape of `tc.pools`, with
`gold["args"]` holding the leaderboard's accepted values per parameter. Items are split by a hash of their id.
"""

import hashlib
import json
import urllib.request

from tc.pools import normalize_tool

COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
DATA_URL = (
    f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}"
    "/berkeley-function-call-leaderboard/bfcl_eval/data/{name}.json"
)
CATEGORIES_WITH_ANSWER = ("simple_python", "multiple", "live_simple", "live_multiple")
CATEGORIES_WITHOUT_CALL = ("irrelevance", "live_irrelevance")
SPLITS = ("dev", "test", "fresh_source")


def split_of(item_id: str) -> str:
    """20% dev (parser and prompt checks), 50% fixed test, 30% source items for the fresh-item generator."""
    bucket = int(hashlib.sha1(item_id.encode()).hexdigest(), 16) % 10
    return SPLITS[0] if bucket < 2 else SPLITS[1] if bucket < 7 else SPLITS[2]


def _read_lines(name: str) -> list[dict]:
    with urllib.request.urlopen(DATA_URL.format(name=name), timeout=120) as response:
        return [json.loads(line) for line in response.read().decode("utf-8").splitlines() if line.strip()]


def _to_item(row: dict, category: str, answer: dict | None) -> dict | None:
    turns = row["question"]
    messages = turns[0] if turns and isinstance(turns[0], list) else turns
    users = [m["content"] for m in messages if m["role"] == "user"]
    tools = [normalize_tool(t) for t in row["function"]]
    if len(turns) != 1 or len(users) != 1 or None in tools or len({t["name"] for t in tools}) != len(tools):
        return None
    gold = None
    if answer is not None:
        if len(answer["ground_truth"]) != 1 or len(answer["ground_truth"][0]) != 1:
            return None
        ((name, args),) = answer["ground_truth"][0].items()
        gold = {"name": name, "args": args}
        tool = next((t for t in tools if t["name"] == name), None)
        # No call can be graded as right when a parameter accepts no value or a required one has no answer.
        if tool is None or any(not accepted for accepted in args.values()):
            return None
        if any(parameter not in args for parameter in tool["parameters"]["required"]):
            return None
    return {
        "id": row["id"],
        "source": f"bfcl_{category}",
        "split": split_of(row["id"]),
        "tools": tools,
        "request": users[0].strip(),
        "gold": gold,
    }


def load_bfcl() -> list[dict]:
    items = []
    for category in CATEGORIES_WITH_ANSWER + CATEGORIES_WITHOUT_CALL:
        answers = {}
        if category in CATEGORIES_WITH_ANSWER:
            answers = {a["id"]: a for a in _read_lines(f"possible_answer/BFCL_v4_{category}")}
        for row in _read_lines(f"BFCL_v4_{category}"):
            item = _to_item(row, category, answers.get(row["id"]))
            if item is not None:
                items.append(item)
    return items
