"""Training pool: three public function-calling datasets read into one item shape.

An item is `{id, source, tools, request, gold}`; `gold` is `{"name", "args": {param: [value]}}`, or None
when the source answers the request without a call. Only the first user turn of a conversation is used.
"""

import ast
import hashlib
import json
import re

from datasets import load_dataset

from tc.calls import parse_calls, sanitize_name

SOURCES = {
    "toolace": "Team-ACE/ToolACE",
    "hermes": "NousResearch/hermes-function-calling-v1",
    "glaive": "glaiveai/glaive-function-calling-v2",
}
GLAIVE_ROWS_SCANNED = 40000

_TOOLACE_MARKER = "Here is a list of functions in JSON format that you can invoke:\n"
_HERMES_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_GLAIVE_CALL = re.compile(r'<functioncall>\s*\{"name":\s*"([^"]+)",\s*"arguments":\s*\'(.*)\'\s*\}', re.DOTALL)


def item_id(source: str, request: str, tools: list[dict]) -> str:
    digest = hashlib.sha1(json.dumps([request, [t["name"] for t in tools]]).encode()).hexdigest()[:16]
    return f"{source}-{digest}"


def normalize_tool(tool: dict) -> dict | None:
    """One tool as `{name, description, parameters}` with a sanitized name, or None when it has no name."""
    tool = tool.get("function", tool)
    if not isinstance(tool.get("name"), str) or not tool["name"].strip():
        return None
    parameters = tool.get("parameters") or {}
    return {
        "name": sanitize_name(tool["name"]),
        "description": tool.get("description") or "",
        "parameters": {
            "type": "object",
            "properties": parameters.get("properties") or {},
            "required": list(parameters.get("required") or []),
        },
    }


def _item(source: str, raw_tools: list, request: str, gold: dict | None) -> dict | None:
    tools = [normalize_tool(t) for t in raw_tools if isinstance(t, dict)]
    request = request.strip()
    if not tools or None in tools or not request or len({t["name"] for t in tools}) != len(tools):
        return None
    if gold is not None:
        gold = {"name": sanitize_name(gold["name"]), "args": {k: [v] for k, v in gold["args"].items()}}
        if gold["name"] not in {t["name"] for t in tools}:
            return None
    return {"id": item_id(source, request, tools), "source": source, "tools": tools, "request": request, "gold": gold}


def _loads(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _toolace(row: dict) -> dict | None:
    turns = row["conversations"]
    if _TOOLACE_MARKER not in row["system"] or len(turns) < 2 or turns[0]["from"] != "user":
        return None
    raw_tools, _ = json.JSONDecoder().raw_decode(row["system"].split(_TOOLACE_MARKER, 1)[1].lstrip())
    answer = turns[1]["value"]
    for name in sorted((t["name"] for t in raw_tools), key=len, reverse=True):
        answer = answer.replace(f"{name}(", f"{sanitize_name(name)}(")
    calls = parse_calls(answer)
    if calls is None or len(calls) > 1:
        return None
    gold = {"name": calls[0].name, "args": calls[0].args} if calls else None
    return _item("toolace", raw_tools, turns[0]["value"], gold)


def _hermes(row: dict) -> dict | None:
    turns = [t for t in row["conversations"] if t["from"] != "system"]
    if len(turns) < 2 or turns[0]["from"] != "human":
        return None
    found = _HERMES_CALL.findall(turns[1]["value"])
    if len(found) != 1:
        return None
    call = _loads(found[0])
    return _item("hermes", json.loads(row["tools"]), turns[0]["value"], {"name": call["name"], "args": call["arguments"]})


def _glaive_tools(system: str) -> list[dict]:
    decoder, tools, position = json.JSONDecoder(), [], system.find("{")
    while position != -1:
        tool, end = decoder.raw_decode(system, position)
        tools.append(tool)
        position = system.find("{", end)
    return tools


def _glaive(row: dict) -> dict | None:
    chat = row["chat"]
    if not chat.startswith("USER:") or "ASSISTANT:" not in chat:
        return None
    request, rest = chat[len("USER:") :].split("ASSISTANT:", 1)
    answer = rest.split("<|endoftext|>", 1)[0]
    gold = None
    if "<functioncall>" in answer:
        match = _GLAIVE_CALL.search(answer)
        if match is None:
            return None
        gold = {"name": match.group(1), "args": json.loads(match.group(2))}
    return _item("glaive", _glaive_tools(row["system"]), request, gold)


def _read(source: str, rows, reader) -> list[dict]:
    items = {}
    for row in rows:
        try:
            item = reader(row)
        except (ValueError, SyntaxError, KeyError, TypeError, AttributeError):
            item = None
        if item is not None and isinstance(item["gold"] and item["gold"]["args"], (dict, type(None))):
            items.setdefault(item["id"], item)
    return list(items.values())


def load_pool() -> list[dict]:
    """All usable single-call and no-call items, in a fixed order."""
    toolace = load_dataset(SOURCES["toolace"], split="train")
    hermes = load_dataset(SOURCES["hermes"], "func_calling_singleturn", split="train")
    glaive = load_dataset(SOURCES["glaive"], split="train").shuffle(seed=0).select(range(GLAIVE_ROWS_SCANNED))
    return _read("toolace", toolace, _toolace) + _read("hermes", hermes, _hermes) + _read("glaive", glaive, _glaive)
