"""Paired diagnostics with one shared draw of voice groups per replicate."""

import re

import numpy as np

SEED = 20261214
DRAWS = 10000
SYSTEMS = ("oral_clean", "edit_oral_clean", "asr_clean", "edit_asr_clean", "asr_oral")
PAIRS = ((SYSTEMS[1], SYSTEMS[0]), (SYSTEMS[3], SYSTEMS[2]))
FIELDS = ("exact", "words_exact", "word_errors", "words", "char_errors", "chars", "empty")


def distance(left, right):
    """Myers bit-vector Levenshtein distance for Unicode code points or word tokens."""
    if left == right:
        return 0
    if len(left) > len(right):
        left, right = right, left
    if not left:
        return len(right)
    bits = {}
    for i, value in enumerate(left):
        bits[value] = bits.get(value, 0) | (1 << i)
    score, marker = len(left), 1 << (len(left) - 1)
    positive, negative = -1, 0
    for value in right:
        eq = bits.get(value, 0)
        x = eq | negative
        d = (((eq & positive) + positive) ^ positive) | eq
        hp, hn = negative | ~(d | positive), positive & d
        score += bool(hp & marker) - bool(hn & marker)
        hp, hn = (hp << 1) | 1, hn << 1
        positive, negative = hn | ~(x | hp), hp & x
    return score


def words(text):
    return re.findall(r"\w+", text.casefold())


def measure(prediction, reference):
    source, target = words(prediction), words(reference)
    if not target:
        raise ValueError("Empty English reference")
    return {
        "exact": int(prediction == reference),
        "words_exact": int(source == target),
        "word_errors": distance(source, target),
        "words": len(target),
        "char_errors": distance(prediction, reference),
        "chars": len(reference),
        "empty": int(not prediction.strip()),
    }


def row_counts(oral, clean, asr, edit_oral, edit_asr):
    return {
        "oral_clean": measure(oral, clean),
        "edit_oral_clean": measure(edit_oral, clean),
        "asr_clean": measure(asr, clean),
        "edit_asr_clean": measure(edit_asr, clean),
        "asr_oral": measure(asr, oral),
    }


def rates(matrix):
    return {
        "exact_rate": matrix[..., 0] / matrix[..., 7],
        "word_exact_rate": matrix[..., 1] / matrix[..., 7],
        "wer": matrix[..., 2] / matrix[..., 3],
        "cer": matrix[..., 4] / matrix[..., 5],
    }


def interval(values):
    return np.quantile(values, [0.025, 0.975], method="linear").tolist()


def summarize(rows, groups, draws=DRAWS):
    if not rows or len(rows) != len(groups):
        raise ValueError("Expected aligned, nonempty observations and voice groups")
    n = len(rows)
    unique, indices = np.unique(groups, return_inverse=True)
    g = len(unique)
    weights = None
    if g >= 2 and draws:
        weights = np.random.default_rng(SEED).multinomial(g, np.full(g, 1 / g), size=draws)
    means, samples, systems, vectors = {}, {}, {}, {}
    for name in SYSTEMS:
        m = vectors[name] = np.array(
            [[r[name][k] for k in FIELDS] + [1] for r in rows], dtype=np.int64
        )
        totals = m.sum(axis=0)
        means[name] = {k: float(v) for k, v in rates(totals).items()}
        systems[name] = {
            **dict(zip(FIELDS, totals[:-1].tolist(), strict=True)),
            **means[name],
            "macro_wer": float(np.mean(m[:, 2] / m[:, 3])),
            "macro_cer": float(np.mean(m[:, 4] / m[:, 5])),
        }
        if weights is not None:
            clusters = np.zeros((g, m.shape[1]), dtype=np.int64)
            np.add.at(clusters, indices, m)
            samples[name] = rates(weights @ clusters)
            systems[name]["ci95"] = {k: interval(v) for k, v in samples[name].items()}
    pairs = {}
    for after, before in PAIRS:
        a, b = vectors[after], vectors[before]
        if not np.array_equal(a[:, [3, 5]], b[:, [3, 5]]):
            raise ValueError("Paired references do not align")
        change = {k: x - means[before][k] for k, x in means[after].items()}
        for j, unit in [(2, "word"), (4, "char")]:
            dif = a[:, j] - b[:, j]
            change[unit + "_better"] = int(np.sum(dif < 0))
            change[unit + "_same"] = int(np.sum(dif == 0))
            change[unit + "_worse"] = int(np.sum(dif > 0))
        if weights is not None:
            change["ci95"] = {
                k: interval(x - samples[before][k]) for k, x in samples[after].items()
            }
        pairs[after + "_minus_" + before] = change
    return {"rows": n, "groups": g, "systems": systems, "paired": pairs}


def report(data, saved):
    selected = [r for r in data if r.id in saved]
    rows = [saved[r.id] for r in selected]

    def subset(keep):
        cases = [c for c in selected if keep(c)]
        return (
            summarize([saved[c.id] for c in cases], [c.voice for c in cases], draws=0)
            if cases
            else None
        )

    return {
        "diagnostic_only": True,
        "complete": len(rows) == 407,
        "bootstrap": {
            "group": "voice_id",
            "seed": SEED,
            "replicates": DRAWS,
            "interval": "paired percentile",
        },
        "overall": summarize(rows, [r.voice for r in selected]),
        "by_subset": {
            "legacy40": subset(lambda c: c.legacy is not None),
            "remaining367": subset(lambda c: c.legacy is None),
            "unchanged_reference": subset(lambda c: c.oral == c.clean),
            "edited_reference": subset(lambda c: c.oral != c.clean),
        },
    }
