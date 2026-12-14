"""Paired ASR on complete MLS Portuguese test and LibriSpeech test-other.

These are the official splits with this project's FLEURS normalization and
decoder. Results are not official leaderboard numbers. See READINGS-TEST.md.
"""

import argparse
import hashlib
import io
import json
import re
import time
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILES = {
    "pt": {
        "dataset": "facebook/multilingual_librispeech",
        "revision": "2e83e61823b4c47dcbcb1980bb88601274127609",
        "path": "portuguese/test-00000-of-00001.parquet",
        "size": 58871912,
        "rows": 871,
        "sha256": "73317666498b6889851a72bea52b116c4744691dda4c8e66b8bd98af0496ba90",
    },
    "en": {
        "dataset": "openslr/librispeech_asr",
        "revision": "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
        "path": "other/test/0000.parquet",
        "size": 332873172,
        "rows": 2939,
        "sha256": "38e0c86a8104585c577badd707ca4331e20fa2c645f46180af0b7bcdecff9249",
    },
}
FLEURS = "73d842e6407c856b450c71c077cf0b3a42f092b532f94b074972301cbae2f81a"
TRAIN_S6 = "0a558b0ac7e49b9c74afb614c9477e6e0e84b47712e9ec17cf771d98cfe30a8e"
TRAIN_S7 = "55c57dfb6d73162574adfa27082c6f1630696b8fa53134ce0d9d7f292d538ece"
MANIFEST = "89a928292a163c186add9765af69cb564a75210dd173c758b73643ca0269bcdd"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verified(path, spec):
    return (
        path.is_file()
        and path.stat().st_size == spec["size"]
        and sha(path) == spec["sha256"]
    )


def download(folder, locale):
    spec = FILES[locale]
    final = folder / f"{locale}.parquet"
    if verified(final, spec):
        print(locale, "verified cached test split", flush=True)
        return
    temp = final.with_suffix(".partial")
    url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{spec['path']}"
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "Accept-Encoding": "identity",
                    "User-Agent": "Fonlume-Readings/1",
                },
            )
            with (
                urllib.request.urlopen(request, timeout=120) as source,
                temp.open("wb") as dest,
            ):
                if source.status != 200:
                    raise OSError("Incomplete HTTP response")
                while chunk := source.read(2**20):
                    dest.write(chunk)
                    if dest.tell() > spec["size"]:
                        raise ValueError("Unexpected file length")
            if not verified(temp, spec):
                raise ValueError("Test split digest mismatch")
            temp.replace(final)
            print(locale, "verified", spec["size"], spec["sha256"], flush=True)
            return
        except (OSError, ValueError) as exc:
            temp.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(
                    f"{locale} download failed: {type(exc).__name__}"
                ) from None
            print(locale, "retry", attempt + 1, flush=True)
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", "--root", type=Path, default=Path("/workspace/official")
    )
    parser.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    parser.add_argument("--training", type=Path, default=Path("/workspace/s7output"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--locale", choices=FILES)
    parser.add_argument(
        "--preflight", action="store_true", help="CPU input audit only, no model"
    )
    args = parser.parse_args()
    if args.fetch:
        if args.preflight:
            parser.error("Use --locale with --preflight")
        args.data.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda locale: download(args.data, locale), FILES))
        return
    if not 1 <= args.batch <= 48 or args.workers <= 0:
        parser.error("Expected --batch 1..48 and positive --workers")
    if not args.out and not args.preflight:
        parser.error("Evaluation requires --out")
    evaluate(args)


def normalized(text):
    """Same as frozen fleurs.normalize, also usable without PyTorch."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def decode(row):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    x, rate = sf.read(io.BytesIO(row.pop("audio")["bytes"]), dtype="float32")
    if rate not in (16000, 48000) or x.ndim != 1 or not len(x):
        raise ValueError("Expected a nonempty 16 or 48 kHz mono test recording")
    if rate == 48000:
        x = resample_poly(x, 1, 3)
    if not np.isfinite(x).all():
        raise ValueError("Invalid test samples")
    pcm = np.rint(x * 32768).clip(-32768, 32767).astype("<i2")
    row["pcm_sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
    row["wave"] = pcm.astype(np.float32) / 32768
    row["speaker"] = str(row.pop("speaker_id"))
    row["chapter"] = str(row.pop("chapter_id"))
    row["ref"] = row.pop("transcript" if "transcript" in row else "text")
    return row


def audit(args):
    import pyarrow.parquet as pq

    spec = FILES[args.locale]
    path = args.data / (args.locale + ".parquet")
    if not verified(path, spec):
        raise ValueError("Missing or changed test split. Run --fetch first.")
    manifest = args.training / "train.jsonl"
    field = None
    if (
        sha(manifest)
        == "4243b36cc81158debb8ed1f2da9254bc87ba593f046db9cd8c892afda256b442"
    ):
        field = manifest
        manifest = args.training.parent / "s7output/train.jsonl"
    manifest_sha = sha(manifest)
    if manifest_sha != MANIFEST:
        raise ValueError("Expected the frozen S7 readings manifest")
    ids, hashes, texts, readers, positions = set(), set(), set(), set(), set()
    samples = 0
    with manifest.open(encoding="utf-8") as file:
        for line in file:
            entry = json.loads(line)
            location = (entry["source"], entry["row"])
            if (
                entry["split"] != "train"
                or entry["id"] in ids
                or entry["sha256"] != entry["pcm_sha256"]
                or entry["sha256"] in hashes
                or location in positions
                or entry["offset"] != samples
            ):
                raise ValueError("Invalid or duplicate training clip")
            ids.add(entry["id"])
            positions.add(location)
            hashes.add(entry["sha256"])
            samples += entry["samples"]
            readers.add((entry["language"], entry["speaker"]))
            texts.add(normalized(entry["normalized"]))
    if field:
        for line in field.read_text().splitlines():
            row = json.loads(line)
            if row["split"] != "train" or row["id"] in ids or row["sha256"] in hashes:
                raise ValueError("Invalid or repeated S8 recording")
            ids.add(row["id"])
            hashes.add(row["sha256"])
            texts.add(normalized(row["normalized"]))
            samples += row["samples"]
    compact = {t.replace(" ", "") for t in texts}
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != spec["rows"]:
        raise ValueError("Wrong test split length")
    fields = [
        "id",
        "speaker_id",
        "chapter_id",
        "audio",
        "transcript" if args.locale == "pt" else "text",
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch in source.iter_batches(batch_size=128, columns=fields):
            rows.extend(pool.map(decode, batch.to_pylist()))
    if len(rows) != spec["rows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete test data or duplicate test IDs")
    for row in rows:
        if row["id"] in ids or row["pcm_sha256"] in hashes:
            raise ValueError("Test ID or decoded PCM found in training")
        ref = normalized(row["ref"])
        if not row["id"] or not ref:
            raise ValueError("Empty test ID or reference")
        row["text_overlap"] = ref in texts
        row["compact_overlap"] = ref.replace(" ", "") in compact
    rows.sort(key=lambda r: (len(r["wave"]), r["id"]))
    test_readers = {(args.locale, r["speaker"]) for r in rows}
    info = {
        "training_rows": len(ids),
        "training_hours": samples / 57600000,
        "manifest_sha256": manifest_sha,
        "field_manifest_sha256": sha(field) if field else None,
        "training_id_overlap": 0,
        "training_pcm_overlap": 0,
        "training_text_overlap": sum(r["text_overlap"] for r in rows),
        "training_compact_text_overlap": sum(r["compact_overlap"] for r in rows),
        "training_speaker_code_overlap": len(readers & test_readers),
        "speakers": len(test_readers),
        "recordings": len(rows),
        "seconds": sum(len(r["wave"]) for r in rows) / 16000,
        "distinct_references": len({normalized(r["ref"]) for r in rows}),
        "distinct_pcm": len({r["pcm_sha256"] for r in rows}),
    }
    return rows, info


def load_runner(args, f, s6, expected_manifest=MANIFEST):
    t = f.t
    torch = t.torch
    if t.transformers.__version__ != "5.27.1":
        raise RuntimeError("Expected Transformers 5.27.1")
    f.checked(Path(f.__file__), FLEURS)
    f.checked(Path(t.__file__), f.s.TRAIN)
    f.checked(Path(f.s.__file__), s6.S5_SCRIPT)
    f.checked(Path(s6.__file__), TRAIN_S6)
    report_path = args.training / "report.json"
    report = json.loads(report_path.read_text())
    if report["study"] not in ("S7", "S8"):
        raise ValueError("Expected the S7 or S8 adapter")
    arm = report["study"].lower()
    script = Path(__file__).with_name(f"train_{arm}.py")
    if arm == "s7":
        f.checked(script, TRAIN_S7)
    expected = {
        "sha256": s6.BASE,
        "split": "train",
        "manifest_sha256": expected_manifest,
        "script_sha256": sha(script),
        "train_sha256": f.s.TRAIN,
        "s5_sha256": s6.S5_SCRIPT,
    }
    for name, value in expected.items():
        if report.get(name) != value:
            raise ValueError(f"Unexpected training {name}")
    adapter = args.training / "adapter.safetensors"
    digest = f.checked(adapter, report["checkpoints"][adapter.name])
    for name, value in s6.BASE.items():
        f.checked(args.base / name, value)
    torch.set_num_threads(4)
    torch.manual_seed(f.s.SEED)
    meta = {
        "base_sha256": t.WEIGHTS,
        "base_files": s6.BASE,
        "study": report["study"],
        "adapter_sha256": digest,
        "report_sha256": sha(report_path),
        "training_script_sha256": report["script_sha256"],
        "train_sha256": f.s.TRAIN,
        "s5_sha256": s6.S5_SCRIPT,
        "s6_sha256": TRAIN_S6,
        "fleurs_sha256": FLEURS,
        "script_sha256": sha(Path(__file__)),
        "strength": 1,
        "batch": args.batch,
        "cap": f.CAP,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": t.transformers.__version__,
    }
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
    weights = t.load_file(str(adapter))
    if weights.keys() != params.keys():
        raise ValueError("Wrong adapter keys")
    with torch.no_grad():
        for key, tensor in weights.items():
            if tensor.shape != params[key].shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid adapter matrix")
            params[key].copy_(tensor)
    return (model, switches, fe, tok), meta


def evaluate_rows(args, rows, writer, runner, f, arm):
    totals = {"base": Counter(), arm: Counter()}
    count = Counter(better=0, worse=0, same=0, changed=0)
    for pos in range(0, len(rows), args.batch):
        group = rows[pos : pos + args.batch]
        outputs = f.batches(args, runner, args.locale, group)
        for row, pair in zip(group, outputs, strict=True):
            record = {
                k: row[k]
                for k in (
                    "id",
                    "speaker",
                    "chapter",
                    "pcm_sha256",
                    "text_overlap",
                    "compact_overlap",
                )
            }
            record["samples"] = len(row["wave"])
            for side, (text, chunks, capped) in zip(totals, pair, strict=True):
                metrics = f.score(row["ref"], text)
                metrics.update(chunks=chunks, capped=capped)
                totals[side].update(metrics)
                record[side] = metrics
            delta = record[arm]["edits"] - record["base"]["edits"]
            count["better" if delta < 0 else "worse" if delta > 0 else "same"] += 1
            count["changed"] += int(pair[0][0] != pair[1][0])
            print(json.dumps(record, sort_keys=True), file=writer)
        writer.flush()
        print(args.locale, arm, pos + len(group), len(rows), flush=True)
    for metrics in totals.values():
        metrics["wer_pct"] = 100 * metrics["edits"] / metrics["words"]
        metrics["cer_pct"] = 100 * metrics["char_edits"] / metrics["chars"]
    return {"paired": count, **totals}


def run(args, rows, info):
    import fleurs as f
    import train_s6 as s6

    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / (args.locale + ".jsonl")
    summary = dest.with_suffix(".json")
    partial = dest.with_suffix(".partial.jsonl")
    interim = summary.with_suffix(".partial.json")
    if any(p.exists() for p in (dest, summary, partial, interim)):
        raise FileExistsError("Use a fresh output folder for each study and repetition")
    runner, meta = load_runner(
        args, f, s6, expected_manifest=info.get("field_manifest_sha256") or MANIFEST
    )
    arm = meta["study"].lower()
    torch = f.t.torch
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with partial.open("x", encoding="utf-8") as file:
        result = evaluate_rows(args, rows, file, runner, f, arm)
    report = {
        "locale": args.locale,
        "split": "test",
        "source": FILES[args.locale],
        "study": meta["study"],
        "metadata": meta,
        "seconds_elapsed": time.perf_counter() - start,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "predictions_sha256": sha(partial),
        "protocol": "Official test split, project normalization and known language. No leaderboard comparison.",
        **info,
        **result,
    }
    with interim.open("x", encoding="utf-8") as file:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=file)
    partial.rename(dest)
    interim.rename(summary)
    print(args.locale, json.dumps(result), flush=True)


def evaluate(args):
    rows, info = audit(args)
    print(args.locale, json.dumps(info), flush=True)
    if not args.preflight:
        run(args, rows, info)


if __name__ == "__main__":
    main()
