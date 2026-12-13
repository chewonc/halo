"""Run a model over items: propose a call per item, grade it, and score calls with each confidence method."""

import re

from tc.calls import CORRECT, VERDICTS, canonical, grade, parse_calls, required_parameters
from tc.prompts import BINARY_QUESTION, CHECK_QUESTION, VERBAL_QUESTION, check_messages, propose_messages
from tc.runner import Runner

CALL_TOKENS = 160
SAMPLES = 5
_NUMBER = re.compile(r"[01](?:\.\d+)?|\.\d+")


def propose(runner: Runner, items: list[dict]) -> list[dict]:
    """One record per item: the text the model wrote, its mean token log-probability and the verdict."""
    prompts = [runner.render(propose_messages(item["tools"], item["request"])) for item in items]
    records = []
    for item, (text, log_probability) in zip(items, runner.generate(prompts, CALL_TOKENS), strict=True):
        calls = parse_calls(text)
        verdict = grade(calls, item["gold"], required_parameters(item))
        records.append(
            {
                "id": item["id"],
                "text": text.strip(),
                "log_probability": log_probability,
                "called": calls != [],
                "verdict": verdict,
                # Right behaviour over all items: a correct call, or no call when no function fits.
                "right": verdict == CORRECT if item["gold"] is not None else calls == [],
            }
        )
    return records


def scored(records: list[dict]) -> list[int]:
    """Positions of the records that hold one readable call, the ones a confidence is defined for."""
    return [i for i, record in enumerate(records) if record["verdict"] is not None]


def _check_prompts(runner: Runner, items: list[dict], records: list[dict], question: str) -> list[str]:
    return [
        runner.render(check_messages(items[i]["tools"], items[i]["request"], records[i]["text"], question))
        for i in scored(records)
    ]


def verdict_probabilities(runner: Runner, items: list[dict], records: list[dict]) -> list[list[float]]:
    """P(A), P(B), P(C), P(D) for each scored call; the confidence is P(A)."""
    return runner.letter_probabilities(_check_prompts(runner, items, records, CHECK_QUESTION), VERDICTS)


def binary_confidence(runner: Runner, items: list[dict], records: list[dict]) -> list[float]:
    prompts = _check_prompts(runner, items, records, BINARY_QUESTION)
    return [row[0] for row in runner.letter_probabilities(prompts, ("A", "B"))]


def verbal_confidence(runner: Runner, items: list[dict], records: list[dict]) -> list[float]:
    """The probability the model writes when asked; 0.5 when it writes no number."""
    prompts = _check_prompts(runner, items, records, VERBAL_QUESTION)
    confidences = []
    for text, _ in runner.generate(prompts, 8):
        match = _NUMBER.search(text)
        confidences.append(min(1.0, float(match.group(0))) if match else 0.5)
    return confidences


def sample_agreement(runner: Runner, items: list[dict], records: list[dict]) -> list[float]:
    """Share of sampled answers that make the same call as the greedy answer."""
    index = scored(records)
    prompts = [runner.render(propose_messages(items[i]["tools"], items[i]["request"])) for i in index]
    agreement = []
    for i, texts in zip(index, runner.generate(prompts, CALL_TOKENS, samples=SAMPLES), strict=True):
        greedy = canonical(parse_calls(records[i]["text"])[0])
        same = [calls is not None and len(calls) == 1 and canonical(calls[0]) == greedy for calls in map(parse_calls, texts)]
        agreement.append(sum(same) / SAMPLES)
    return agreement
