"""Text form of a function call: parse a model's output, render a gold call, grade one against the other.

A call is written `[name(param=value, ...)]`, the prompt-mode form of the Berkeley Function Calling
Leaderboard. Grading follows the leaderboard's AST checker for single calls.
"""

import ast
import json
import re
from dataclasses import dataclass

VERDICTS = ("A", "B", "C", "D")
CORRECT, WRONG_FUNCTION, WRONG_ARGUMENTS, NO_CALL_NEEDED = VERDICTS

_NAME_CHARS = re.compile(r"[^0-9A-Za-z_.]")
_LOOSE_CHARS = re.compile(r"[ ,./\-_*^]")
_CALL_SPAN = re.compile(r"\[\s*[A-Za-z_][0-9A-Za-z_.]*\s*\(.*\)\s*\]", re.DOTALL)
_BARE_WORDS = {"true": True, "false": False, "null": None, "none": None}


@dataclass(frozen=True)
class Call:
    name: str
    args: dict


def sanitize_name(name: str) -> str:
    """Make a tool name writable as a Python call target; a leading digit gets an underscore."""
    cleaned = _NAME_CHARS.sub("_", name.strip())
    return f"_{cleaned}" if cleaned[:1].isdigit() else cleaned


def _literal(node: ast.expr):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        if isinstance(node, ast.Name):
            return _BARE_WORDS.get(node.id.lower(), node.id)
        return ast.unparse(node)


def parse_calls(text: str) -> list[Call] | None:
    """Return the calls a model wrote, [] when it wrote none, None when a call is there but unreadable."""
    span = _CALL_SPAN.search(text)
    if span is None:
        return []
    try:
        tree = ast.parse(span.group(0).strip(), mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.List) or not tree.body.elts:
        return None
    calls = []
    for node in tree.body.elts:
        if not isinstance(node, ast.Call) or node.args or any(k.arg is None for k in node.keywords):
            return None
        calls.append(Call(ast.unparse(node.func), {k.arg: _literal(k.value) for k in node.keywords}))
    return calls


def render_call(call: Call) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in call.args.items())
    return f"[{call.name}({args})]"


def canonical(call: Call) -> str:
    """A string equal for two calls that name the same function with the same argument values."""
    return json.dumps([call.name, _loose(call.args)], sort_keys=True, default=str)


def _loose(value):
    if isinstance(value, str):
        return _LOOSE_CHARS.sub("", value).lower().replace("'", '"')
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_loose(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _loose(item) for key, item in value.items()}
    return str(value)


def _value_matches(value, accepted: list) -> bool:
    for option in accepted:
        if isinstance(option, (dict, list)) and _loose(value) == _loose(option):
            return True
        if isinstance(option, dict) and isinstance(value, dict) and all(isinstance(v, list) for v in option.values()):
            if set(value) <= set(option) and all(_value_matches(value[k], option[k]) for k in value) and all(
                "" in option[k] for k in option if k not in value
            ):
                return True
        elif isinstance(option, list) and isinstance(value, (list, tuple)) and len(option) == len(value):
            if all(_value_matches(v, [o]) for v, o in zip(value, option, strict=True)):
                return True
        elif not isinstance(option, (dict, list)) and _loose(value) == _loose(option):
            if isinstance(value, bool) == isinstance(option, bool):
                return True
    return False


def arguments_match(call: Call, gold_args: dict, required: list[str]) -> bool:
    """`gold_args` maps each parameter to its accepted values; "" among them marks it optional."""
    if any(param not in call.args for param in required):
        return False
    for param, value in call.args.items():
        if param not in gold_args or not _value_matches(value, gold_args[param]):
            return False
    return all(param in call.args or "" in accepted for param, accepted in gold_args.items())


def required_parameters(item: dict) -> list[str]:
    """Required parameters of the function an item's gold call names; none when no function fits."""
    if item["gold"] is None:
        return []
    return next(t["parameters"]["required"] for t in item["tools"] if t["name"] == item["gold"]["name"])


def grade(calls: list[Call] | None, gold: dict | None, required: list[str]) -> str | None:
    """Verdict letter for a proposed call, or None when the model proposed no single readable call.

    `gold` is `{"name": ..., "args": {param: [accepted values]}}`, or None when no function fits the request.
    """
    if not calls or len(calls) != 1:
        return None
    call = calls[0]
    if gold is None:
        return NO_CALL_NEEDED
    if call.name != gold["name"]:
        return WRONG_FUNCTION
    return CORRECT if arguments_match(call, gold["args"], required) else WRONG_ARGUMENTS
