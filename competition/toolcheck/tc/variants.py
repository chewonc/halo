"""Rewrites of an item that keep its request: more tools, no fitting tool, new names, new order.

The same rewrites build training variants from the training pool and fresh evaluation items from the
held-out source split, from a seed alone.
"""

import copy
import random

FUNCTION_SUFFIXES = ("v2", "api", "tool", "op", "svc")
PARAMETER_SUFFIXES = ("value", "arg", "in", "field")
VARIANT_SHARE = 0.25


def add_distractors(item: dict, donors: list[dict], rng: random.Random, count: int) -> dict:
    """Add up to `count` tools of other items, then shuffle the tool order."""
    out = copy.deepcopy(item)
    names = {tool["name"] for tool in out["tools"]}
    donors = [donor for donor in donors if donor["tools"]]
    for donor in rng.sample(donors, min(len(donors), 4 * count)):
        tool = rng.choice(donor["tools"])
        if tool["name"] not in names and len(names) < len(item["tools"]) + count:
            out["tools"].append(copy.deepcopy(tool))
            names.add(tool["name"])
    rng.shuffle(out["tools"])
    return out


def remove_gold_tool(item: dict, donors: list[dict], rng: random.Random) -> dict:
    """Drop the tool the request needs, so that the right behaviour is to call nothing."""
    out = copy.deepcopy(item)
    out["tools"] = [tool for tool in out["tools"] if tool["name"] != item["gold"]["name"]]
    out["gold"] = None
    return add_distractors(out, donors, rng, 0 if out["tools"] else 2)


def rename(item: dict, rng: random.Random) -> dict:
    """Give every function and every top-level parameter a new name, consistently in tools and gold."""
    out = copy.deepcopy(item)
    function_suffix, parameter_suffix = rng.choice(FUNCTION_SUFFIXES), rng.choice(PARAMETER_SUFFIXES)
    for tool in out["tools"]:
        tool["name"] = f"{tool['name']}_{function_suffix}"
        parameters = tool["parameters"]
        parameters["properties"] = {f"{k}_{parameter_suffix}": v for k, v in parameters["properties"].items()}
        parameters["required"] = [f"{k}_{parameter_suffix}" for k in parameters["required"]]
    if out["gold"] is not None:
        out["gold"] = {
            "name": f"{out['gold']['name']}_{function_suffix}",
            "args": {f"{k}_{parameter_suffix}": v for k, v in out["gold"]["args"].items()},
        }
    return out


def fresh_items(source: list[dict], seed: int, no_call_share: float = 0.25) -> list[dict]:
    """One new item per source item: renamed, with one to three extra tools, and sometimes without its tool."""
    rng = random.Random(seed)
    items = []
    for item in source:
        new = rename(item, rng)
        donors = [other for other in source if other["id"] != item["id"]]
        if new["gold"] is not None and rng.random() < no_call_share:
            new = remove_gold_tool(new, donors, rng)
        new = add_distractors(new, donors, rng, rng.randint(1, 3))
        new["id"], new["split"] = f"fresh-{seed}-{item['id']}", "fresh"
        items.append(new)
    return items


def with_training_variants(items: list[dict], seed: int) -> list[dict]:
    """The items, plus a no-fitting-tool rewrite and a more-tools rewrite for a share of those with a gold call."""
    rng = random.Random(seed)
    out = list(items)
    for item in items:
        if item["gold"] is None or rng.random() >= 2 * VARIANT_SHARE:
            continue
        donors = rng.sample(items, 8)
        rewrite = remove_gold_tool if rng.random() < 0.5 else add_distractors
        variant = rewrite(item, donors, rng) if rewrite is remove_gold_tool else rewrite(item, donors, rng, 3)
        variant["id"] = f"{item['id']}-{rewrite.__name__}"
        out.append(variant)
    return out
