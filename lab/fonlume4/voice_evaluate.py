"""Per-recording counts for paired FLEURS tests. Never export hypotheses."""

import argparse
import json
import os
import time
from pathlib import Path

import acoustic
from voice_train import a, attach, f, load_model, sound, t, torch

S8 = "d0f7c01414295b5e67a9521dc25e5778865b70952bcc01dc6c1be359d67d58f8"


def configure(model, folder):
    if (folder / "report.json").exists():
        report = json.loads((folder / "report.json").read_text())
        entry = report["best"]
        if not report["complete"] or entry != min(
            report["history"], key=lambda r: r["objective"]
        ):
            raise ValueError("Incomplete training")
        path, digest = (
            folder / str(entry["step"]) / "adapter.safetensors",
            entry["sha256"],
        )
        switches, params = attach(model)
        if report["identity"].get("bridge"):
            params.update(acoustic.augment(model, switches))
    else:
        path, digest = folder / "adapter.safetensors", S8
        switches, params = a.s.attach(model)
    f.checked(path, digest)
    state = t.load_file(str(path))
    if set(state) != set(params):
        raise ValueError("Unexpected adapter keys")
    with torch.no_grad():
        for name, p in params.items():
            tensor = state[name]
            if tensor.shape != p.shape or not torch.isfinite(tensor).all():
                raise ValueError("Bad tensor", name)
            p.copy_(tensor)
            p.requires_grad_(False)
            if name.endswith(".delta"):
                p.data = p.to(torch.bfloat16)
    return switches, digest


def evaluate(args, runner, texts, folder, digest, locale, snr):
    clock = time.monotonic()
    dest = folder / (locale + ("-noise" if snr else "-clean") + ".jsonl")
    folder.mkdir(exist_ok=True, parents=True)
    if dest.exists() and dest.with_suffix(".json").exists():
        lock = json.loads(dest.with_suffix(".json").read_text())
        if lock["weights"] != digest or lock["counts"] != t.sha(dest):
            raise ValueError("Output collision")
        return
    rows = f.load(args.fleurs, locale)
    sound.mark_inputs(rows, texts, snr)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as out:
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            pairs = f.batches(args, runner, locale[:2], batch)
            for row, pair in zip(batch, pairs, strict=True):
                result = {key: row[key] for key in ("sid", "name", "pcm_sha256")}
                for key, (text, chunks, capped) in zip(
                    ("base", "adapted"), pair, strict=True
                ):
                    result[key] = dict(
                        f.score(row["ref"], text), chunks=chunks, capped=capped
                    )
                print(json.dumps(result, separators=(",", ":")), file=out)
            if start % 256 == 0:
                print(
                    folder.name,
                    locale,
                    snr,
                    start + len(batch),
                    round(time.monotonic() - clock, 1),
                    flush=True,
                )
    tmp.replace(dest)
    report = {
        "revision": f.REV,
        "source": f.FILES[locale],
        "weights": digest,
        "counts": t.sha(dest),
        "rows": len(rows),
        "snr": snr,
        "locale": locale,
        "seconds": time.monotonic() - clock,
        "script": t.sha(Path(__file__)),
        "peak": torch.cuda.max_memory_allocated(),
        "batch": 64,
        "cap": f.CAP,
    }
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("completed", folder.name, locale, snr, report["seconds"], flush=True)


def main(args):
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    tasks = [
        (w, locale, db)
        for w in args.weights
        for locale in ("pt_br", "en_us")
        for db in (None, 12)
    ]
    texts = set()
    for split in ("train", "dev"):
        manifest = args.data / (split + ".jsonl")
        for w in args.weights:
            if (w / "report.json").exists():
                identity = json.loads((w / "report.json").read_text())["identity"]
                f.checked(manifest, identity["data"][manifest.name])
        texts.update(
            f.normalize(json.loads(line)["normalized"])
            for line in manifest.read_text().splitlines()
        )
    for folder, locale, snr in tasks[rank::world]:
        model, fe, tok = load_model(args.base)
        switches, digest = configure(model, folder)
        evaluate(
            args,
            (model, switches, fe, tok),
            texts,
            args.out / folder.name,
            digest,
            locale,
            snr,
        )
        del model, fe, tok, switches
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fleurs", type=Path, default=Path("/workspace/fleurs"))
    cli.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--weights", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
