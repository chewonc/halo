"""Build the training pool and the evaluation items, and remove pool items that overlap the evaluation.

Writes pool.jsonl, bfcl.jsonl and overlap_report.json into the output directory. Runs on CPU.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tc.bfcl import load_bfcl
from tc.pools import load_pool

NEAR_DUPLICATE_JACCARD = 0.6
DEV_SHARE_PERCENT = 5
MAX_PROMPT_CHARACTERS = 6000

_WORDS = re.compile(r"[a-z0-9]+")


def shingles(text: str) -> set[str]:
    words = _WORDS.findall(text.lower())
    return {" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))}


def overlap_reason(item: dict, exact: set[str], names: set[str], index: dict, eval_shingles: list[set]) -> str | None:
    """Why a pool item is too close to the evaluation pool, or None when it is not."""
    own = shingles(item["request"])
    if " ".join(sorted(own)) in exact:
        return "same_request"
    if names & {tool["name"].lower() for tool in item["tools"]}:
        return "shared_function_name"
    candidates = Counter(position for shingle in own for position in index.get(shingle, ()))
    for position, shared in candidates.items():
        if shared / len(own | eval_shingles[position]) >= NEAR_DUPLICATE_JACCARD:
            return "near_duplicate_request"
    return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bfcl, pool = load_bfcl(), load_pool()
    eval_shingles = [shingles(item["request"]) for item in bfcl]
    exact = {" ".join(sorted(s)) for s in eval_shingles}
    names = {tool["name"].lower() for item in bfcl for tool in item["tools"]}
    index = defaultdict(list)
    for position, item_shingles in enumerate(eval_shingles):
        for shingle in item_shingles:
            index[shingle].append(position)

    kept, removed = [], Counter()
    for item in pool:
        reason = overlap_reason(item, exact, names, index, eval_shingles)
        if reason is None and len(json.dumps(item["tools"])) + len(item["request"]) > MAX_PROMPT_CHARACTERS:
            reason = "too_long"
        if reason is not None:
            removed[f"{item['source']}:{reason}"] += 1
            continue
        bucket = int(hashlib.sha1(item["id"].encode()).hexdigest(), 16) % 100
        kept.append({**item, "split": "dev" if bucket < DEV_SHARE_PERCENT else "train"})

    write_jsonl(args.out / "pool.jsonl", kept)
    write_jsonl(args.out / "bfcl.jsonl", bfcl)
    report = {
        "pool_read": dict(Counter(item["source"] for item in pool)),
        "pool_kept": dict(Counter(f"{item['source']}:{item['split']}" for item in kept)),
        "pool_removed": dict(removed),
        "bfcl": dict(Counter(f"{item['source']}:{item['split']}" for item in bfcl)),
        "near_duplicate_jaccard": NEAR_DUPLICATE_JACCARD,
    }
    (args.out / "overlap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
