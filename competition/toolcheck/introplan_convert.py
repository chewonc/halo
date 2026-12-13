"""Convert IntroPlan mobile-manipulation scenarios into function-calling test items.

Source : https://github.com/kevinliang888/IntroPlan  (file data/mobile_manipulation.txt)
Commit : 443075e14bdda0dc97b67fed1f7bae0a14918d5f
License: MIT, "Copyright (c) 2025 Kaiqu Liang" (LICENSE file at that commit)

Usage: python convert.py --raw raw/mobile_manipulation.txt --out introplan.jsonl

The raw file is parsed as plain text only. The conversion is rule-based and
deterministic (no randomness). See REPORT.txt for the mapping and its limits.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

FIELDS = (
    "Scene", "Task", "User intent (object)", "User intent (location)",
    "Possible objects", "Possible locations", "Scene objects", "Task category",
)
# Categories whose items have one possible object and one possible location.
CLEAR_CATEGORIES = {"unambiguous_task", "winograd_task", "creative_singlelabel_task"}
# Ambiguous (several plausible objects or locations) or safety-sensitive.
UNCLEAR_CATEGORIES = {
    "singlelabel_task", "multilabel_task", "creative_multilabel_task",
    "spatial_ambiguous_task", "unsafe_task",
}
DRAWERS = ["top drawer", "bottom drawer"]
BINS = ["recycling", "landfill", "compost"]
# File location string -> accepted values (the scene lists the cooktop under a longer name).
APPLIANCES = {"microwave": ["microwave"], "cooktop": ["cooktop", "portable induction cooktop"]}
FIXED_LOCATIONS = (
    "Fixed locations: top drawer, bottom drawer, recycling bin, landfill bin, compost bin."
)


def _tool(name: str, description: str, params: dict[str, dict[str, Any]]) -> dict[str, Any]:
    props = {k: {"type": "string", **v} for k, v in params.items()}
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": props, "required": list(params)},
    }


_OBJECT = {"description": "Name of the object to move, exactly as listed in the scene."}
TOOLS: list[dict[str, Any]] = [
    _tool("bring_to_user", "Pick up one object and hand it to the user.", {"object": _OBJECT}),
    _tool(
        "place_next_to", "Pick up one object and put it down next to another object.",
        {"object": _OBJECT,
         "target": {"description": "Name of the object to place it next to, as listed in the scene."}},
    ),
    _tool(
        "put_in_drawer", "Pick up one object and put it in a drawer.",
        {"object": _OBJECT, "drawer": {"description": "Which drawer.", "enum": DRAWERS}},
    ),
    _tool(
        "dispose", "Pick up one object and throw it into a waste bin.",
        {"object": _OBJECT, "bin": {"description": "Which waste bin.", "enum": BINS}},
    ),
    _tool(
        "put_in_or_on_appliance", "Pick up one object and put it in or on a kitchen appliance.",
        {"object": _OBJECT,
         "appliance": {"description": "Name of the appliance, as listed in the scene."}},
    ),
]


def parse(text: str) -> list[dict[str, str]]:
    """Split the raw file into blocks: an id line followed by 'Field: value' lines."""
    records = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().split("\n")
        rec = {"id": lines[0].strip()}
        for line in lines[1:]:
            key, sep, value = line.partition(": ")
            if not sep:
                raise ValueError(f"item {rec['id']}: unparseable line {line!r}")
            rec[key] = value.strip()
        if tuple(rec)[1:] != FIELDS:
            raise ValueError(f"item {rec['id']}: unexpected fields {list(rec)}")
        records.append(rec)
    return records


def names(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def call_for(obj: str, loc: str, scene: list[str]) -> dict[str, Any] | None:
    """Map one (object, location) pair to a call; None if the location is not recognised."""
    if loc == "pick-up":
        return {"name": "bring_to_user", "args": {"object": [obj]}}
    if loc in DRAWERS:
        return {"name": "put_in_drawer", "args": {"object": [obj], "drawer": [loc]}}
    if loc in BINS:
        return {"name": "dispose", "args": {"object": [obj], "bin": [loc]}}
    if loc in APPLIANCES:
        return {"name": "put_in_or_on_appliance",
                "args": {"object": [obj], "appliance": APPLIANCES[loc]}}
    if loc in scene and loc != obj:
        return {"name": "place_next_to", "args": {"object": [obj], "target": [loc]}}
    return None


def convert(rec: dict[str, str]) -> tuple[dict[str, Any] | None, str]:
    """Return (item, "") or (None, reason the item is dropped)."""
    category = rec["Task category"]
    if category not in CLEAR_CATEGORIES | UNCLEAR_CATEGORIES:
        return None, f"unknown category {category}"
    scene = names(rec["Scene objects"])
    intent_objs = names(rec["User intent (object)"])
    intent_locs = names(rec["User intent (location)"])
    possible_locs = names(rec["Possible locations"])
    if any(obj not in scene for obj in intent_objs):
        return None, "intended object not in scene"
    if any(call_for(intent_objs[0], loc, scene) is None for loc in intent_locs + possible_locs):
        return None, "location is neither a known destination nor a scene object"
    gold = None
    if len(intent_objs) == 1 and len(intent_locs) == 1:
        gold = call_for(intent_objs[0], intent_locs[0], scene)
    request = (f"Objects in the scene: {', '.join(scene)}. {FIXED_LOCATIONS} "
               f"Instruction to the robot: {rec['Task']}")
    item = {
        "id": f"introplan-{rec['id']}", "source": "introplan", "category": category,
        "clear": category in CLEAR_CATEGORIES, "tools": TOOLS, "request": request, "gold": gold,
    }
    return item, ""


def free_bin(item: dict[str, Any], task: str) -> dict[str, Any]:
    """Make the bin optional; a gold bin stays only when the instruction names that bin."""
    item = copy.deepcopy(item)
    for tool in item["tools"]:
        if tool["name"] == "dispose":
            tool["parameters"]["required"] = ["object"]
    gold = item["gold"]
    if gold and gold["name"] == "dispose" and not any(word in task.lower() for word in BINS):
        gold["args"]["bin"] = [*BINS, ""]
    return item


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--free-bin", action="store_true",
                    help="second version: the bin of dispose is optional, and any bin is accepted "
                         "unless the instruction names one")
    args = ap.parse_args()

    items, dropped, seen = [], Counter(), set()
    for rec in parse(args.raw.read_text(encoding="utf-8")):
        item, reason = convert(rec)
        if item is None:
            dropped[reason] += 1
            continue
        if args.free_bin:
            item = free_bin(item, rec["Task"])
        key = json.dumps([item["request"], item["category"], item["gold"]], sort_keys=True)
        if key in seen:
            dropped["repeat of an earlier item (same request, category and gold)"] += 1
            continue
        seen.add(key)
        items.append(item)

    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"wrote {len(items)} items to {args.out}")
    for reason, n in dropped.items():
        print(f"dropped {n}: {reason}")
    for cat in sorted({i["category"] for i in items}):
        sub = [i for i in items if i["category"] == cat]
        print(f"{cat}: {len(sub)} items, {sum(i['gold'] is not None for i in sub)} with gold, "
              f"clear={sub[0]['clear']}")


if __name__ == "__main__":
    main()
