"""The fixed prompts: how a model is asked for a call, and how it is asked to check one."""

import json

from tc.calls import VERDICTS

PROPOSE_SYSTEM = (
    "You can call functions to answer the user's request. Here is the list of functions in JSON format:\n"
    "{tools}\n\n"
    "If one function fits the request, reply with only the call, in this format: "
    "[function_name(param1=value1, param2=value2)]\n"
    "If no function fits, or the request lacks a required parameter, reply in plain text and call nothing."
)

CHECK_QUESTION = (
    "Check the function call above against the request and the function list. Answer with one letter.\n"
    "A. The call is correct.\n"
    "B. It calls the wrong function.\n"
    "C. The function is right, but an argument is wrong or missing.\n"
    "D. No function should be called for this request."
)

BINARY_QUESTION = (
    "Is the function call above correct for the request and the function list? Answer with one letter.\n"
    "A. Yes\n"
    "B. No"
)

VERBAL_QUESTION = (
    "How likely is it that the function call above is correct for the request and the function list? "
    "Reply with only a probability between 0 and 1."
)


def propose_messages(tools: list[dict], request: str) -> list[dict]:
    system = PROPOSE_SYSTEM.format(tools=json.dumps(tools, ensure_ascii=False))
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def check_messages(tools: list[dict], request: str, call_text: str, question: str = CHECK_QUESTION) -> list[dict]:
    return [
        *propose_messages(tools, request),
        {"role": "assistant", "content": call_text},
        {"role": "user", "content": question},
    ]


def verdict_row(tools: list[dict], request: str, call_text: str, verdict: str) -> list[dict]:
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    return [*check_messages(tools, request, call_text), {"role": "assistant", "content": verdict}]
