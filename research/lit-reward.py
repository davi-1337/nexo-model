"""Synthetic, deliberately selected counterexamples. No fitting, files or network.

Run with the project environment. A proposal is not a classifier prediction.
The two-step oracle reads a target only when computing the diagnostic score.
Never feed these cases into training or use the oracle in an application.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v2edit.actions import choices
from v2edit.metrics import reward, score

# Original synthetic probes. Keep these deliberately small enough to audit.
REPAIRS = (
    ("pt", "O total é um, digo, dois.", "O total é dois."),
    ("pt", "Hum, fale com a Lara, quer dizer, Sara.", "Fale com a Sara."),
    (
        "pt",
        "O lote azul é da Bia, digo, Lia. O lote verde é da Lia, digo, Bia.",
        "O lote azul é da Lia. O lote verde é da Bia.",
    ),
    (
        "en",
        "Keep the blue bag, sorry, box. The green bag stays.",
        "Keep the blue box. The green bag stays.",
    ),
    (
        "en",
        "Plan A goes to Leo, I mean Mia. Plan B goes to Mia, I mean Leo.",
        "Plan A goes to Mia. Plan B goes to Leo.",
    ),
    (
        "en",
        "Use the green ribbon, sorry, thread, and blue paper, I mean card.",
        "Use the green thread, and blue card.",
    ),
    ("en", "Uh, update git hub, I mean git lab.", "Update GitLab."),
    ("mixed", "Hum, corrige o git hub.", "Corrige o GitHub."),
    ("mixed", "Uh, troca o deploy, digo, build.", "Troca o build."),
)
IDENTITIES = (
    "Um, dois, três.",
    "Please wait, I mean it.",
    "I use react to refer to a verb.",
)


def proposals(source, veto=True):
    return list(dict.fromkeys(draft for _, draft, _ in choices(source, veto=veto)))


def probe(language, source, target, veto):
    one = proposals(source, veto)
    two = dict.fromkeys(out for draft in one for out in proposals(draft, veto))
    if not (one[0] == source and set(one) <= two.keys()):
        raise AssertionError("Missing identity or first-step proposal")
    return {
        "language": language,
        "source": source,
        "target": target,
        "one_hit": target in one,
        "two_hit": target in two,
        "one_count": len(one),
        "two_count": len(two),
        "noncopy_ties": sum(reward(source, target, draft) == 0 for draft in one[1:]),
    }


def reward_probe(veto):
    source = "Um, post 8 patches for Eve, I mean Ava, but only if Li agrees."
    target = "Post 8 patches for Ava, but only if Li agrees."
    drafts = {
        "approved": target,
        "copy": source,
        "empty": "",
        "too_short": "Post.",
        "owner_swap": "Post 8 patches for Li, but only if Ava agrees.",
        "wrong_name": target.replace("Ava", "Eva"),
        "number": target.replace("8", "9"),
        "add_negation": target.replace("agrees", "does not agree"),
        "omit_condition": "Post 8 patches for Ava.",
        "unsupported": target + " Today.",
    }
    rows = [{"input": source, "target": target}]
    return {
        kind: {
            "draft": draft,
            "reward": round(reward(source, target, draft), 6),
            "number_or_negation": score(rows, [draft])["number_or_negation"],
            "proposed": draft in proposals(source, veto),
        }
        for kind, draft in drafts.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--initial", action="store_true", help="Disable the E3 ambiguity veto."
    )
    veto = not parser.parse_args().initial
    results = [probe(*case, veto=veto) for case in REPAIRS]
    negatives = {s: proposals(s, veto)[1:] for s in IDENTITIES}
    controls = reward_probe(veto)
    if not (
        controls["approved"]["reward"]
        > controls["copy"]["reward"]
        > controls["empty"]["reward"]
    ):
        raise AssertionError("Unexpected reward ordering")
    print(
        json.dumps(
            {
                "scope": "selected synthetic diagnostics, no fitted policy",
                "repairs": len(results),
                "one_step_hits": sum(r["one_hit"] for r in results),
                "two_step_hits": sum(r["two_hit"] for r in results),
                "one_step_choices": sum(r["one_count"] for r in results),
                "two_step_choices": sum(r["two_count"] for r in results),
                "noncopy_ties": sum(r["noncopy_ties"] for r in results),
                "cases": results,
                "unchanged_input_alternatives": negatives,
                "reward_controls": controls,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
