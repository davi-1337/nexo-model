"""Fit decoder LoRA on balanced bilingual speech. No test data selection."""
import argparse
import json
import math
import platform
import resource
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from corpus import SEED, jsonl, load_rows, sample, sound, write_json
from fetch import DATA, HERE, sha
from model import base, digest, flattened, labels, loss, mel

CONFIG = {"seed": SEED, "per_language": 512, "batch": 4, "lr": .0005,
          "optimizer": "Adam", "clip_norm": 1., "rank": 8, "alpha": 16}


def init():
    mx.random.seed(SEED)
    model = base(True)
    optimizer = optim.Adam(learning_rate=CONFIG["lr"])
    return model, optimizer


def prepare(model, rows):
    f = model.encoder(mx.stack([mel(sound(r)) for r in rows]))
    return f, *labels(rows)


def update(model, optimizer, inputs):
    value, gradients = nn.value_and_grad(model, loss)(model, *inputs)
    grads, size = optim.clip_grad_norm(gradients, CONFIG["clip_norm"])
    optimizer.update(model, grads)
    mx.eval(value, size, model.trainable_parameters(), optimizer.state)
    if not math.isfinite(value.item()) or not math.isfinite(size.item()):
        raise ValueError("Unstable step")
    return value.item(), size.item()


def save(folder, model, optimizer):
    folder.mkdir(parents=True, exist_ok=True)
    for key, tensors in [("adapter", flattened(model)), ("adam", dict(tree_flatten(optimizer.state)))]:
        tmp = folder / f"{key}.part.safetensors"
        mx.save_safetensors(str(tmp), tensors)
        tmp.replace(folder / f"{key}.safetensors")
    return {file.name: sha(file) for file in sorted(folder.glob("*.safetensors"))}


def restore(folder):
    model = base(checkpoint=folder / "adapter.safetensors")
    optimizer = optim.Adam(learning_rate=CONFIG["lr"])
    optimizer.state = tree_unflatten(list(mx.load(str(folder / "adam.safetensors")).items()))
    return model, optimizer


def smoke(rows):
    model, optimizer = init()
    inputs = prepare(model, rows[:2])
    initial = digest(model, True)
    frozen = digest(model, False)
    shuffled = loss(model, inputs[0][::-1], *inputs[1:]).item()
    steps = [update(model, optimizer, inputs) for _ in range(16)]
    folder = DATA / "smoke"
    save(folder, model, optimizer)
    continued = restore(folder)
    expected = update(model, optimizer, inputs)
    resumed = update(*continued, inputs)
    report = dict(initial=steps[0], final=expected, reversed_features_loss=shuffled, resumed=resumed,
                  changed=digest(model, True)!=initial, frozen=digest(model,False)==frozen,
                  resumed_matches=digest(model, True)==digest(continued[0], True),
                  readers=[r["speaker"] for r in rows[:2]])
    write_json(DATA / "smoke.json", report)
    print(report, flush=True)
    if not (report["resumed_matches"] and report["frozen"] and report["changed"]
            and expected[0]<steps[0][0]<shuffled):
        raise ValueError("Smoke test failed")


def train(rows, resume=False, stop_halfway=False):
    out = DATA / "s1"
    out.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    model, optimizer = init()
    frozen, initial = digest(model, False), digest(model, True)
    batch = CONFIG["batch"]
    steps = len(rows) // batch
    metadata = dict(config=CONFIG, steps=steps, initial_sha256=initial, frozen_sha256=frozen,
                    trainable=sum(p.size for p in flattened(model).values()),
                    total=sum(p.size for _, p in tree_flatten(model.parameters())),
                    manifest_sha256=sha(DATA/"manifest.jsonl"), base_sha256=sha(DATA/"weights/weights.npz"),
                    sources={p.name:sha(p) for p in [HERE / name for name in
                        ["train.py", "model.py", "corpus.py", "uv.lock", "../../research/speech-protocol.md"]]},
                    mac=platform.mac_ver()[0], arch=platform.machine(),
                    audio_hours=sum(r["samples"] for r in rows) / 57600000)
    start = 0
    record = out / "steps.jsonl"
    if resume:
        checkpoint = json.loads((out / "latest.json").read_text())
        start = checkpoint["step"]
        folder = out / str(start)
        if metadata != json.loads((out / "setup.json").read_text()):
            raise ValueError("Different run configuration")
        for name, checksum in checkpoint["hashes"].items():
            if sha(folder / name) != checksum:
                raise ValueError("Unexpected checkpoint file")
        model, optimizer = restore(folder)
        steps_log = [json.loads(s) for s in record.read_text().splitlines()[:start]]
        if len(steps_log)!=start or int(optimizer.state["step"].item()) != start:
            raise ValueError("Missing training steps")
        jsonl(record, steps_log)
    else:
        if record.exists():
            raise FileExistsError("Use --resume or set SPEECH_DATA to a fresh directory")
        smoke(rows)
        write_json(out / "setup.json", metadata)
        jsonl(out / "selection.jsonl", ({"id":r["id"]} for r in rows))
    print(metadata, flush=True)
    with record.open("a") as log:
        for i in range(start, steps):
            begin = time.perf_counter()
            inputs = prepare(model, rows[i*batch:(i+1)*batch])
            nll, size = update(model, optimizer, inputs)
            row = dict(step=i+1, loss=nll, grad_norm=size, tokens=inputs[-1].sum().item(),
                       seconds=time.perf_counter()-begin, mlx_peak_bytes=mx.get_peak_memory())
            print(json.dumps(row), file=log, flush=True)
            if i == 0 or (i+1)%32==0 or i+1 in [steps//2, steps]:
                print(row, flush=True)
            if (i+1)%32==0 or i+1 in [steps//2, steps]:
                if frozen!=digest(model, False) or initial==digest(model, True):
                    raise ValueError("Incorrect parameter update")
                hashes = save(out / str(i+1), model, optimizer)
                write_json(out / "latest.json", dict(step=i+1, hashes=hashes))
            if stop_halfway and i+1 == steps//2:
                return
    if start == steps:
        return
    summary = dict(steps=steps, start=start, wall_seconds=time.perf_counter()-t0,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   mlx_peak_bytes=mx.get_peak_memory(), final_sha256=digest(model, True),
                   frozen_sha256=digest(model, False))
    write_json(out / "end.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-halfway", action="store_true")
    args = p.parse_args()
    all_rows = load_rows()
    pt, en = [sample(all_rows, "train", lang, CONFIG["per_language"]) for lang in ("pt","en")]
    if len(pt)!=CONFIG["per_language"] or len(en)!=CONFIG["per_language"]:
        raise ValueError("Unexpected training coverage")
    train([r for pair in zip(pt,en,strict=True) for r in pair], args.resume, args.stop_halfway)
