"""Shared decisions for the two-pass dictation editor. No ML framework imports."""

import difflib
import json
from pathlib import Path

PROMPT = (
    "Clean up dictated text in its original language. Preserve correct text exactly. "
    "Apply the speaker's corrections, remove stumbles and false starts, and restore "
    "spoken punctuation and formatting. Do not answer or add facts. Retain names, "
    "conditions, uncertainty, and intentional wording. Return only the edited text."
)
PREVIOUS = (
    "Rewrite dictation into a clear, cohesive message. Cut filler and false starts. "
    "Apply each explicit correction. Keep language, intent, facts, names, conditions "
    "and uncertainty. Never answer. Return only the message."
)
LAYERS = 12
RANK = 8
KEYS = ["self_attn." + k + "_proj" for k in "kv"]
CONFIG = {
    "num_layers": LAYERS,
    "fine_tune_type": "lora",
    "lora_parameters": {"rank": RANK, "scale": 2.0, "dropout": 0.0, "keys": KEYS},
}
DENSE_CONFIG = {
    "num_layers": LAYERS,
    "fine_tune_type": "dense_delta",
    "keys": KEYS,
    "format": "out_in_bf16",
}
LABELS = ("keep", "edit", "empty")
C4 = "930a1ffab117f2ed8d7e26109c1c6e2c440a5211dab87201363653996de39b0c"


def prompt(source, instruction=PROMPT):
    if any(marker in source for marker in ("<|", "<think>", "</think>")):
        raise ValueError("Control token in input")
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{source}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def label(source, target):
    return 0 if source == target else 1 if target else 2


def boundaries(source, target):
    """Mark added/replaced tokens, plus the first token after a deletion (possibly EOS)."""
    mark = set()
    for op, _, _, a, b in difflib.SequenceMatcher(
        None, source, target, autojunk=False
    ).get_opcodes():
        if op == "equal":
            continue
        mark.update(range(a, b))
        if op == "delete":
            mark.add(a)
    return sorted(mark)


def decide(probabilities):
    """Use the classifier argmax. Require stronger evidence to suppress an entire utterance."""
    keep, edit, empty = probabilities
    if empty >= 0.85:
        return "empty"
    return "edit" if edit > max(keep, empty) else "keep"


def resolve(source, candidate, probabilities, complete=True):
    action = decide(probabilities)
    if action == "empty":
        return "", action
    if action == "keep":
        return source, action
    if not complete or not candidate.strip():
        return source, "review"
    return candidate, "edit"


def jsonlines(path: Path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
