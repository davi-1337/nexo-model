"""Generate review-only drafts. Does not insert text or execute commands."""

import argparse
import json
import sys
from pathlib import Path

from mlx_lm import generate

from .diagnostics import open_model
from .rewrite import OUT, prefix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, default=OUT / "167")
    args = p.parse_args()
    m, t = open_model(args.adapter)
    for line in sys.stdin:
        raw = line.removesuffix("\n")
        ids = prefix(t, raw)
        result = (
            generate(m, t, prompt=ids, max_tokens=96, verbose=False).strip()
            if raw.strip() and len(ids) < 256
            else raw
        )
        print(
            json.dumps(
                {"source": raw, "draft": result or raw, "review": True},
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
