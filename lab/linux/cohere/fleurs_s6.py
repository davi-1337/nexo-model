"""Paired S6 FLEURS run using exactly the S5 batch, prompt and scoring functions."""

import argparse
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import fleurs as f
import train_s6 as s6
from train import torch

TRAIN_S6 = "0a558b0ac7e49b9c74afb614c9477e6e0e84b47712e9ec17cf771d98cfe30a8e"
MANIFEST = "1d0d1793fdc1292ea907e5099d5b65cdf875338b7a43624f5bfa5575c69ea70b"
FLEURS = "73d842e6407c856b450c71c077cf0b3a42f092b532f94b074972301cbae2f81a"
t = f.t


def verify(path):
    report = json.loads((path / "report.json").read_text())
    checks = {
        "study": "S6",
        "step": 64,
        "sha256": s6.BASE,
        "script_sha256": TRAIN_S6,
        "train_sha256": f.s.TRAIN,
        "s5_sha256": s6.S5_SCRIPT,
        "fleurs_sha256": FLEURS,
        "manifest_sha256": MANIFEST,
        "revision": f.REV,
        "split": "train",
        "per_language_quota": s6.QUOTA,
        "examples_by_language": {"pt": 256, "en": 256},
    }
    for key, value in checks.items():
        if report[key] != value:
            raise ValueError(f"Unexpected training {key}")
    if len(report["trace"]) != 64:
        raise ValueError("Incomplete training")
    f.checked(Path(s6.__file__), TRAIN_S6)
    f.checked(Path(t.__file__), f.s.TRAIN)
    f.checked(Path(f.s.__file__), s6.S5_SCRIPT)
    f.checked(Path(f.__file__), FLEURS)
    f.checked(path / "train.jsonl", MANIFEST)
    return f.checked(
        path / "adapter.safetensors", report["checkpoints"]["adapter.safetensors"]
    )


def run(args, runner, locale, meta):
    start = time.perf_counter()
    dst = args.out / (locale + ".jsonl")
    partial = args.out / (locale + ".partial.jsonl")
    if dst.exists() or dst.with_suffix(".json").exists():
        raise FileExistsError(dst)
    rows = f.load(args.data, locale)
    print(locale, "loaded", len(rows), flush=True)
    torch.cuda.reset_peak_memory_stats()
    totals = {"base": Counter(), "s6": Counter()}
    count = Counter(better=0, worse=0, same=0, changed=0)
    with partial.open("x", encoding="utf-8") as writer:
        for start_index in range(0, len(rows), 64):
            group = rows[start_index : start_index + 64]
            outputs = f.batches(args, runner, locale[:2], group)
            for row, pair in zip(group, outputs, strict=True):
                record = {
                    "sid": row["sid"],
                    "name": row["name"],
                    "samples": len(row["wave"]),
                }
                for arm, (text, chunks, capped) in zip(totals, pair, strict=True):
                    metrics = f.score(row["ref"], text)
                    metrics.update(chunks=chunks, capped=capped)
                    totals[arm].update(metrics)
                    record[arm] = {"text": text, **metrics}
                delta = record["s6"]["edits"] - record["base"]["edits"]
                count["better" if delta < 0 else "worse" if delta > 0 else "same"] += 1
                count["changed"] += int(pair[0][0] != pair[1][0])
                print(json.dumps(record, ensure_ascii=False), file=writer)
            writer.flush()
            print(
                locale,
                start_index + len(group),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    for m in totals.values():
        m["wer_pct"] = 100 * m["edits"] / m["words"]
        m["cer_pct"] = 100 * m["char_edits"] / m["chars"]
    partial.rename(dst)
    summary = {
        "locale": locale,
        "recordings": len(rows),
        "sentences": len({r["sid"] for r in rows}),
        "seconds": sum(len(r["wave"]) for r in rows) / 16000,
        "sample_count_mismatches": sum(len(r["wave"]) != r["ns"] for r in rows),
        "seconds_elapsed": time.perf_counter() - start,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "metadata": meta,
        "tsv_sha256": f.FILES[locale][1],
        "audio_sha256": f.FILES[locale][2],
        "predictions_sha256": t.sha(dst),
        "paired": count,
        **totals,
    }
    dst.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(locale, json.dumps({"paired": count, **totals}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    p.add_argument("--training", type=Path, default=Path("/workspace/s6output"))
    p.add_argument("--data", type=Path, default=Path("/workspace/fleurs"))
    p.add_argument("--out", type=Path, default=Path("/workspace/fleurs_s6"))
    p.add_argument("--locales", nargs="+", choices=list(f.FILES), default=list(f.FILES))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    digest = verify(args.training)
    if t.transformers.__version__ != "5.27.1":
        raise RuntimeError("Expected Transformers 5.27.1")
    for name, sha in s6.BASE.items():
        f.checked(args.base / name, sha)
    meta = {
        "base_sha256": t.WEIGHTS,
        "adapter_sha256": digest,
        "train_sha256": f.s.TRAIN,
        "s5_sha256": s6.S5_SCRIPT,
        "s6_sha256": TRAIN_S6,
        "fleurs_sha256": FLEURS,
        "script_sha256": t.sha(Path(__file__)),
        "manifest_sha256": MANIFEST,
        "config_sha256": s6.BASE["config.json"],
        "tokenizer_sha256": s6.BASE["tokenizer.json"],
        "processor_sha256": s6.BASE["processor_config.json"],
        "strength": 1,
        "batch": 64,
        "cap": f.CAP,
        "revision": f.REV,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": t.transformers.__version__,
        "cuda": torch.version.cuda,
    }
    print(json.dumps(meta), flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(f.s.SEED)
    tok = t.Tokenizer.from_file(str(args.base / "tokenizer.json"))
    fe = t.CohereAsrFeatureExtractor(
        **json.loads((args.base / "processor_config.json").read_text())[
            "feature_extractor"
        ]
    )
    fe.dither = 0.0
    model = (
        t.CohereAsrV2ForConditionalGeneration.from_pretrained(
            str(args.base),
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    switches, params = f.s.attach(model)
    weights = t.load_file(str(args.training / "adapter.safetensors"))
    if weights.keys() != params.keys():
        raise ValueError("Wrong adapter keys")
    with torch.no_grad():
        for key, tensor in weights.items():
            if tensor.shape != params[key].shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid adapter entry")
            params[key].copy_(tensor)
    failed = []
    for locale in args.locales:
        try:
            run(args, (model, switches, fe, tok), locale, meta)
        except Exception:  # noqa: BLE001 - evaluate other languages before reporting failure
            traceback.print_exc()
            failed.append(locale)
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed locales: {failed}")


if __name__ == "__main__":
    main()
