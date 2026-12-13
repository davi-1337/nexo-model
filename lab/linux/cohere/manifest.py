"""Materialize the exact public S3 training order on CPU without importing MLX."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PREP = ROOT / ".local/v2/asrprep"
MANIFEST = PREP / "train.jsonl"
DIGEST = "0138d56c49b79d8eadfcfed0648ba22e0d4f72619e2d6a4a0566235a6cc921ea"
FIELDS = (
    "language",
    "text",
    "normalized",
    "wav",
    "split",
    "id",
    "license",
    "pcm_sha256",
    "source",
)


def verified(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Training manifest differs from the original 256-example run")
    return [json.loads(line) for line in data.splitlines()]


def select():
    sys.path.insert(0, str(ROOT / "lab/speech"))
    from corpus import load_rows, sample

    # Same sampler, limit and order as nano/study.py training_rows()[:256].
    rows = load_rows()
    pt, en = (sample(rows, "train", lang, 512) for lang in ("pt", "en"))
    chosen = [r for pair in zip(pt, en, strict=True) for r in pair][:256]
    if len({r["id"] for r in chosen}) != 256:
        raise ValueError("Missing or repeated training IDs")
    for i, r in enumerate(chosen):
        if (
            r["split"] != "train"
            or r["upstream_split"] != "train"
            or r["license"] != "CC-BY-4.0"
        ):
            raise ValueError("Ineligible source")
        if r["language"] != ("pt", "en")[i % 2] or r["wav"] != f"wav/{r['id']}.wav":
            raise ValueError("Changed language order or waveform path")
        yield {key: r[key] for key in FIELDS}


def main():
    data = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in select()
    ).encode("utf-8")
    rows = verified(data)
    PREP.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(MANIFEST)
    print(f"Verified {len(rows)} training records, SHA-256 {DIGEST}")


if __name__ == "__main__":
    main()
