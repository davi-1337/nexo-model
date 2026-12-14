"""Longer, clearer suggestions with the C1 continuation. Always show the source."""

PROMPT = (
    "Rewrite dictation into a clear, cohesive message. Cut filler and false starts. "
    "Apply each explicit correction. Keep language, intent, facts, names, conditions "
    "and uncertainty. Never answer. Return only the message."
)


def compose(m, t, source, serial=False):
    from .lookahead import preview

    text = preview(
        m, t, source, window=0 if serial else 16, instruction=PROMPT, budget=288
    )
    return {
        "source": source,
        "suggestion": text,
        "review": True,
        "reason": "candidate" if text != source else "unchanged",
        "model": "Fonlume 3 Compose C1",
    }
