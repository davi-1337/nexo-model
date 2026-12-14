"""Run the exact paired decoder for S8. Check both training manifests."""

import argparse
import json
from pathlib import Path
from collections import Counter

import fleurs as f
import fleurs_s7 as earlier
import readings_test as readings
import train_s6 as s6

MANIFEST = "4243b36cc81158debb8ed1f2da9254bc87ba593f046db9cd8c892afda256b442"
ADAPTER = "d0f7c01414295b5e67a9521dc25e5778865b70952bcc01dc6c1be359d67d58f8"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locale", choices=["pt_br", "en_us"], required=True)
    p.add_argument("--noise-db", type=int, choices=[12])
    p.add_argument("--root", type=Path, default=Path("/workspace"))
    args = p.parse_args()
    args.training = args.root / "s8output"
    args.batch = 64
    args.base = args.root / "cohere"
    args.out = args.root / ("fleurs_s8_noise12" if args.noise_db else "fleurs_s8")
    args.out.mkdir(parents=True, exist_ok=True)
    previous = args.root / "s7output/train.jsonl"
    f.checked(previous, readings.MANIFEST)
    f.checked(args.training / "adapter.safetensors", ADAPTER)
    f.checked(args.training / "train.jsonl", MANIFEST)
    texts, _ = earlier.train_texts(previous)
    more = [
        json.loads(r) for r in (args.training / "train.jsonl").read_text().splitlines()
    ]
    assert len(more) == 1504 and all(r["split"] == "train" for r in more)
    texts.update(f.normalize(r["normalized"]) for r in more)
    assert not {r["id"] for r in more}.intersection(
        r["name"] for r in f.load(args.root / "fleurs", args.locale)
    )
    runner, meta = readings.load_runner(args, f, s6, expected_manifest=MANIFEST)
    meta.update(
        earlier_manifest_sha256=readings.MANIFEST,
        field_test_sha256=f.t.sha(Path(__file__)),
        noise_db=args.noise_db,
    )
    rows = f.load(args.root / "fleurs", args.locale)
    earlier.mark_inputs(rows, texts, args.noise_db)
    totals = {"base": Counter(), "s8": Counter()}
    count = Counter(better=0, same=0, worse=0)
    path = args.out / (args.locale + ".jsonl")
    with path.open("x") as out:
        for start in range(0, len(rows), args.batch):
            group = rows[start : start + args.batch]
            for r, outputs in zip(
                group, f.batches(args, runner, args.locale[:2], group), strict=True
            ):
                item = {k: r[k] for k in ("sid", "name", "pcm_sha256")}
                for k, (text, chunks, caps) in zip(totals, outputs, strict=True):
                    metrics = f.score(r["ref"], text)
                    metrics.update(chunks=chunks, capped=caps)
                    totals[k].update(metrics)
                    item[k] = metrics
                d = item["s8"]["edits"] - item["base"]["edits"]
                count["better" if d < 0 else "same" if d == 0 else "worse"] += 1
                print(json.dumps(item), file=out)
            print(args.locale, start + len(group), flush=True)
    for c in totals.values():
        c.update(
            wer_pct=100 * c["edits"] / c["words"],
            cer_pct=100 * c["char_edits"] / c["chars"],
        )
    report = {
        "metadata": meta,
        "recordings": len(rows),
        "locale": args.locale,
        "paired": count,
        "predictions_sha256": f.t.sha(path),
        **totals,
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(totals)


if __name__ == "__main__":
    main()
