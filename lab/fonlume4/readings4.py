"""Paired MLS Portuguese and LibriSpeech test-other evaluation on one node.

Only rank zero reads the two Parquet files. No decoded text leaves the scoring
function. Keep the per-recording counts private and share only summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import voice_metrics as vm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "linux/cohere"))
import readings_test as official

BATCH = 48
ARMS = ("base", "adapted")
LANGS = ("pt", "en")
TRAIN = {
    "train.jsonl": "55fc6546938aac76d67f62b7482b7db82b067ca50d1130df011169ebbd4c6910",
    "dev.jsonl": "89f0c47f763f3922fa4b634f548d086602aac5b39f4b5656bad65bed3f181e85",
}
CHECK = vm.require


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=vm.distinct)


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda lang: official.download(folder, lang), LANGS))


def exclusions(data):
    """Training and development are both off limits for reuse."""
    texts, pcm = set(), set()
    for name, expected in TRAIN.items():
        path = data / name
        CHECK(official.sha(path) == expected, f"Wrong {name} in the training folder")
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                CHECK(
                    row["split"] == path.stem and row["sha256"] not in pcm,
                    "Repeated or mislabeled training clip",
                )
                pcm.add(row["sha256"])
                texts.add(official.normalized(row["normalized"]))
    return pcm, texts, {s.replace(" ", "") for s in texts}


def decode_split(folder, lang, workers):
    import pyarrow.parquet as pq

    spec = official.FILES[lang]
    path = folder / (lang + ".parquet")
    CHECK(
        official.verified(path, spec), "Missing or changed test split. Run fetch first."
    )
    source = pq.ParquetFile(path)
    CHECK(source.metadata.num_rows == spec["rows"], "Wrong Parquet row count")
    fields = [
        "id",
        "speaker_id",
        "chapter_id",
        "audio",
        "transcript" if lang == "pt" else "text",
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for chunk in source.iter_batches(
            batch_size=64, columns=fields, use_threads=False
        ):
            yield from pool.map(official.decode, chunk.to_pylist())


def stage(rows, blocked, stream, expected):
    """Write a temporary 16 kHz cache, retaining only reference metadata in RAM."""
    forbidden, texts, compact = blocked
    identifiers, speakers = set(), {}
    digests, refs = Counter(), Counter()
    exact = joined = samples = 0
    entries = []
    for row in rows:
        ref = official.normalized(row["ref"])
        uid = row["id"]
        speaker = row["speaker"]
        CHECK(uid and ref and speaker.strip() and speaker != "None", "Invalid test row")
        CHECK(uid not in identifiers, "Duplicate test ID")
        identifiers.add(uid)
        digest = row["pcm_sha256"]
        CHECK(digest not in forbidden, "Test PCM found in training or development")
        digests[digest] += 1
        refs[ref] += 1
        exact += int(ref in texts)
        joined += int(ref.replace(" ", "") in compact)
        x = np.rint(row.pop("wave") * 32768).astype("<i2")
        CHECK(vm.digest(x.tobytes()) == digest, "Test PCM round-trip failed")
        entries.append(
            {
                "id": uid,
                "ref": row["ref"],
                "speaker": speakers.setdefault(speaker, len(speakers)),
                "offset": stream.tell() // 2,
                "samples": len(x),
                "words": len(ref.split()),
                "chars": len(ref),
            }
        )
        stream.write(x.tobytes())
        samples += len(x)
    CHECK(len(entries) == expected, "Incomplete test split")
    entries.sort(key=lambda r: (r["samples"], r["id"]))
    for i, r in enumerate(entries):
        del r["id"]
        r["index"] = i
    return entries, {
        "recordings": len(entries),
        "speakers": len(speakers),
        "samples": samples,
        "seconds": samples / 16000,
        "distinct_pcm": len(digests),
        "repeated_pcm_rows": len(entries) - len(digests),
        "distinct_references": len(refs),
        "repeated_reference_rows": len(entries) - len(refs),
        "train_dev_pcm_overlap": sum(n for k, n in digests.items() if k in forbidden),
        "train_dev_normalized_text_overlap": exact,
        "train_dev_compact_text_overlap": joined,
    }


def batches(total, world):
    """Partition complete length-sorted batches, including each final short one."""
    number = 0
    for lang in LANGS:
        for first in range(0, total[lang], BATCH):
            yield number % world, lang, range(first, min(first + BATCH, total[lang]))
            number += 1


def plan_key(lang, r):
    return lang, r["index"], r["speaker"], r["words"], r["chars"]


def plan_hash(keys):
    return vm.digest(json.dumps(sorted(keys), separators=(",", ":")).encode())


def prepare(args, cache, world):
    blocked = exclusions(args.data)
    splits, audit = {}, {}
    with cache.open("xb") as stream:
        for lang in LANGS:
            splits[lang], audit[lang] = stage(
                decode_split(args.official, lang, args.workers),
                blocked,
                stream,
                official.FILES[lang]["rows"],
            )
    tasks = [[] for _ in range(world)]
    keys = []
    for rank, lang, positions in batches({k: len(v) for k, v in splits.items()}, world):
        rows = [splits[lang][i] for i in positions]
        tasks[rank].append((lang, rows))
        keys.extend(plan_key(lang, r) for r in rows)
    return tasks, {"audit": audit, "plan_sha256": plan_hash(keys)}


def scores(args, runner, f, pcm, tasks):
    """Return only integer counts. Neither hypothesis nor reference is logged."""
    for lang, rows in tasks:
        group = []
        for row in rows:
            start = row["offset"]
            wave = pcm[start : start + row["samples"]].astype(np.float32) / 32768
            CHECK(len(wave) == row["samples"], "Short temporary PCM cache")
            group.append({"wave": wave})
        pairs = f.batches(args, runner, lang, group)
        for row, pair in zip(rows, pairs, strict=True):
            item = {
                "lang": lang,
                "speaker": row["speaker"],
                "index": row["index"],
                "changed": int(pair[0][0] != pair[1][0]),
            }
            for side, (hyp, chunks, capped) in zip(ARMS, pair, strict=True):
                stats = f.score(row["ref"], hyp)
                stats.update(chunks=chunks, capped=capped)
                vm.validate(stats, chunks=True)
                CHECK(
                    (stats["words"], stats["chars"]) == (row["words"], row["chars"]),
                    "Reference normalization drift",
                )
                item[side] = stats
            yield item


def save_shard(private, rank, rows, details):
    path = private / f"rank-{rank}.jsonl"
    tmp = path.with_suffix(".partial")
    n = 0
    with tmp.open("x", encoding="utf-8") as out:
        for item in rows:
            print(json.dumps(item, sort_keys=True, separators=(",", ":")), file=out)
            n += 1
    tmp.replace(path)
    write(
        path.with_suffix(".json"),
        {**details, "rank": rank, "rows": n, "sha256": official.sha(path)},
    )


def collect(private, meta):
    world = meta["world"]
    CHECK(vm.natural(world) and world > 0, "Bad world size")
    totals = {lang: official.FILES[lang]["rows"] for lang in LANGS}
    owner = {
        (lang, i): rank
        for rank, lang, indices in batches(totals, world)
        for i in indices
    }
    counts = {lang: {} for lang in LANGS}
    keys = []
    hashes = []
    for rank in range(world):
        stem = f"rank-{rank}"
        shard = read(private / (stem + ".json"))
        CHECK(
            shard["rank"] == rank and shard["weights"] == meta["weights"],
            "Mixed ranks or checkpoints",
        )
        digests = {}
        n = 0
        for row in vm.records(private, stem, digests):
            CHECK(
                set(row) == {"lang", "index", "speaker", "changed", *ARMS},
                "Unexpected private fields",
            )
            lang, i = row["lang"], row["index"]
            CHECK(
                vm.natural(i) and owner.get((lang, i)) == rank, "Wrong batch assignment"
            )
            CHECK(i not in counts[lang], "Duplicate output recording")
            CHECK(
                vm.natural(row["speaker"])
                and vm.natural(row["changed"])
                and row["changed"] <= 1,
                "Invalid private counts",
            )
            for side in ARMS:
                vm.validate(row[side], chunks=True)
            before, after = (row[s] for s in ARMS)
            CHECK(before["chunks"] == after["chunks"], "Inconsistent chunk count")
            CHECK(
                row["changed"] or all(before[k] == after[k] for k in vm.COUNTS),
                "Unchanged transcripts with unequal counts",
            )
            keys.append(plan_key(lang, {**row, **before}))
            counts[lang][i] = row
            n += 1
        CHECK(
            shard["rows"] == n and shard["sha256"] == digests[stem + ".jsonl"],
            "Changed counts file",
        )
        hashes.append(shard["sha256"])
    for lang in LANGS:
        CHECK(
            len(counts[lang]) == totals[lang] == meta["audit"][lang]["recordings"],
            "Incomplete paired test",
        )
        CHECK(
            len({r["speaker"] for r in counts[lang].values()})
            == meta["audit"][lang]["speakers"],
            "Incomplete speaker coverage",
        )
    CHECK(
        meta["plan_sha256"] == plan_hash(keys),
        "Changed reference lengths or speaker assignments",
    )
    return {k: [v[i] for i in range(len(v))] for k, v in counts.items()}, hashes


def summarize(counts, draws=vm.DRAWS, seed=vm.SEED):
    cells, groups, arms = {}, {}, {}
    for lang, rows in counts.items():
        groups[lang] = [(lang, r["speaker"]) for r in rows]
        arms[lang] = {s: [r[s] for r in rows] for s in ARMS}
        cells[lang] = vm.counts_by_group(groups[lang], arms[lang])
    samples = vm.resample(cells, np.random.default_rng(seed), draws)
    result = {}
    for lang, rows in counts.items():
        report, _ = vm.evaluate(
            groups[lang], arms[lang], {"adapted_minus_base": ARMS}, samples[lang]
        )
        report["changed"] = sum(r["changed"] for r in rows)
        for i, side in enumerate(ARMS):
            report["arms"][side]["95pct_ci"] = {
                k + "_pct": vm.interval(samples[lang][:, i, j])
                if len(cells[lang]) > 1
                else None
                for j, k in enumerate(vm.RATES)
            }
        result[lang] = report
    return result


def aggregate(out):
    private = out / "private"
    meta = read(private / "run.json")
    CHECK(
        meta["sources"] == official.FILES and meta["batch"] == BATCH,
        "Wrong evaluation lock",
    )
    CHECK(
        meta["training"] == TRAIN and vm.valid_hash(meta["weights"]),
        "Wrong training lock",
    )
    counts, hashes = collect(private, meta)
    report = {
        **meta,
        "shard_sha256": hashes,
        "bootstrap": {
            "unit": "speaker within each corpus",
            "draws": vm.DRAWS,
            "seed": vm.SEED,
            "interval": "paired 95% percentile",
            "sign": "adapted minus base in percentage points",
        },
        "protocol": "All official rows retained. Known language, greedy decode, project normalization. Not leaderboard scores.",
        "tests": summarize(counts),
    }
    write(out / "summary.json", report)


def verify_run(args, vt):
    report = read(args.weights / "report.json")
    identity = report["identity"]
    CHECK(report["complete"] and identity["data"] == TRAIN, "Wrong training run")
    CHECK(identity["base"] == vt.a.s6.BASE, "Wrong base checkpoint")
    CHECK(
        report["best"] == min(report["history"], key=lambda x: x["objective"]),
        "Wrong development selection",
    )
    for name, digest in identity["base"].items():
        vt.f.checked(args.base / name, digest)
    vt.f.checked(Path(vt.f.__file__), official.FLEURS)
    expected = report["best"]["sha256"]
    return {
        "weights": expected,
        "step": report["best"]["step"],
        "base": identity["base"],
        "training": TRAIN,
        "training_report_sha256": official.sha(args.weights / "report.json"),
        "sources": official.FILES,
        "batch": BATCH,
        "cap": vt.f.CAP,
        "scripts": {
            Path(p).name: official.sha(Path(p))
            for p in (
                __file__,
                vm.__file__,
                official.__file__,
                vt.__file__,
                vt.f.__file__,
                vt.acoustic.__file__,
                HERE / "voice_evaluate.py",
            )
        },
        "torch": str(vt.torch.__version__),
        "transformers": vt.t.transformers.__version__,
        "cuda": vt.torch.version.cuda,
        "device": vt.torch.cuda.get_device_name(),
    }


def run(args):
    import voice_evaluate as evaluate
    import voice_train as vt

    torch, dist = vt.torch, vt.dist
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    CHECK(
        rank == int(os.getenv("LOCAL_RANK", "0"))
        and world == int(os.getenv("LOCAL_WORLD_SIZE", "1")),
        "One node only",
    )
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(vt.SEED)
    if world > 1:
        dist.init_process_group("gloo")
    start = time.monotonic()
    private = args.out / "private"
    try:
        if rank == 0:
            args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
            private.mkdir(mode=0o700)
        context = (
            tempfile.TemporaryDirectory(dir=private) if rank == 0 else nullcontext()
        )
        with context as work:
            payloads = None
            if rank == 0:
                meta = verify_run(args, vt)
                cache = Path(work) / "audio.pcm"
                tasks, inputs = prepare(args, cache, world)
                meta.update(inputs, world=world)
                payloads = [(str(cache), meta["weights"], part) for part in tasks]
                print("Verified both splits. Starting paired decodes.", flush=True)
            if world > 1:
                local = [None]
                dist.scatter_object_list(local, payloads, src=0)
                cache, expected, part = local[0]
            else:
                cache, expected, part = payloads[0]
            model, fe, tok = vt.load_model(args.base, verify=False)
            switches, digest = evaluate.configure(model, args.weights)
            CHECK(digest == expected, "Unexpected candidate weights")
            pcm = np.memmap(cache, mode="r", dtype="<i2")
            runner = model, switches, fe, tok
            save_shard(
                private,
                rank,
                scores(args, runner, vt.f, pcm, part),
                {"weights": digest},
            )
            del pcm
            print("Completed worker", rank, "batches", len(part), flush=True)
            if world > 1:
                dist.barrier()
        if rank == 0:
            meta["seconds_including_preparation"] = time.monotonic() - start
            write(private / "run.json", meta)
            aggregate(args.out)
            print("Verified summary", args.out / "summary.json", flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    for mode in ("fetch", "run", "aggregate"):
        sub = commands.add_parser(mode)
        if mode != "aggregate":
            sub.add_argument(
                "--official", type=Path, default=Path("/workspace/official")
            )
        if mode != "fetch":
            sub.add_argument("--out", type=Path, required=True)
        if mode == "run":
            sub.add_argument("--data", type=Path, default=Path("/workspace/audio"))
            sub.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
            sub.add_argument("--weights", type=Path, required=True)
            sub.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.mode == "run":
        if args.workers < 1:
            p.error("Expected positive --workers")
        run(args)
    elif args.mode == "fetch":
        fetch(args.official)
    else:
        aggregate(args.out)


if __name__ == "__main__":
    main()
