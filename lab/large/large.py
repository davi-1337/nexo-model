"""Local S3 comparison on a frozen 6-bit Cohere Transcribe 2 checkpoint."""

import argparse
import json
import os
import resource
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx import nn, optimizers
from mlx.utils import tree_flatten, tree_unflatten
from mlx_audio.stt import load

from download import BASE, HERE, OUT, SHA, sha, verify

sys.path.insert(0, str(HERE.parent / "nano"))
import study as nano
from corpus import jsonl, sound, write_json
from evaluate import metrics, paired, select, summary, timer
from model import flattened

SEED = 315
LR = 0.00015
ADAPTER = OUT / "64/adapter.safetensors"


class QuantizedUpdate(nn.Module):
    """Only the new matrices are differentiable. Original projections stay packed."""

    def __init__(self, projection):
        super().__init__()
        self.proj = projection
        if not isinstance(projection, nn.QuantizedLinear) or projection.bits != 6:
            raise ValueError("Expected 6-bit cross-attention projections")
        out_dim, packed = projection.weight.shape
        in_dim = projection.group_size * projection.scales.shape[1]
        if in_dim * projection.bits != packed * 32 or (out_dim, in_dim) != (1024, 1024):
            raise ValueError("Unexpected logical projection shape")
        scale = in_dim**-0.5
        self.lora_a = mx.random.uniform(-scale, scale, (in_dim, 4))
        self.lora_b = mx.zeros((4, out_dim))
        self.strength = 1.0

    def __call__(self, x):
        result = self.proj(x)
        if not self.strength:
            return result
        update = (x @ self.lora_a) @ self.lora_b
        return result + (2 * self.strength * update).astype(result.dtype)


def switch(model, strength):
    for layer in model.model["decoder"].layers:
        for projection in (layer.encoder_attn.q_proj, layer.encoder_attn.v_proj):
            projection.strength = strength


def restore(model, path):
    params = flattened(model)
    saved = mx.load(str(path))
    if saved.keys() != params.keys() or any(
        v.shape != saved[k].shape for k, v in params.items()
    ):
        raise ValueError("Wrong LoRA layout")
    model.load_weights(list(saved.items()), strict=False)
    mx.eval(model.parameters())


def network(checkpoint=None):
    mx.random.seed(SEED)
    model = load(str(BASE))
    model.eval()
    model.freeze()
    model._frontend.config.dither = 0.0
    for layer in model.model["decoder"].layers:
        for attr in ["q_proj", "v_proj"]:
            original = getattr(layer.encoder_attn, attr)
            setattr(layer.encoder_attn, attr, QuantizedUpdate(original))
    params = flattened(model)
    if sum(p.size for p in params.values()) != 131072 or any(
        ".lora_" not in k for k in params
    ):
        raise ValueError("Incorrect trainable tensors")
    if checkpoint:
        restore(model, checkpoint)
    mx.eval(model.parameters())
    return model


def identity():
    return {
        "seed": SEED,
        "learning_rate": LR,
        "base_sha256": SHA,
        "rank": 4,
        "alpha": 8,
        "manifest": sha(nano.DATA / "manifest.jsonl"),
        "code": {
            str(p.relative_to(HERE.parents[1])): sha(p)
            for p in [
                HERE / "large.py",
                HERE / "download.py",
                HERE / "assets.json",
                HERE.parent / "nano/study.py",
                HERE.parent / "speech/corpus.py",
                HERE.parent / "speech/evaluate.py",
                HERE.parent / "speech/train.py",
                HERE.parents[1] / "research/large-protocol.md",
            ]
        },
    }


def optimizer(folder=None):
    opt = optimizers.Adam(learning_rate=LR)
    if folder:
        opt.state = tree_unflatten(
            list(mx.load(str(folder / "adam.safetensors")).items())
        )
    return opt


def pilot():
    train = nano.training_rows()[:4]
    model = network()
    switch(model, 0)
    batch = nano.make_batch(model, train)
    raw = nano.loss(model, *batch).item()
    switch(model, 1)
    before = nano.loss(model, *batch).item()
    wrong = nano.loss(model, batch[0][::-1], batch[1][::-1], *batch[2:]).item()
    opt = optimizer()
    first = nano.step(model, opt, batch)
    for _ in range(11):
        nano.step(model, opt, batch)
    folder = OUT / "pilot"
    nano.save(folder, model, opt)
    after = nano.step(model, opt, batch)[0]
    next_params = flattened(model)
    restore(model, folder / "adapter.safetensors")
    again = nano.step(model, optimizer(folder), batch)[0]
    same = all(
        mx.array_equal(next_params[k], x).item() for k, x in flattened(model).items()
    )
    report = {
        "base": raw,
        "start": before,
        "reversed": wrong,
        "first_grad": first[1],
        "after": after,
        "restored": again,
        "exact_resume": same,
        "trainable": sum(p.size for p in next_params.values()),
        "identity": identity(),
    }
    print(report, flush=True)
    if not (same and before == raw and after < before < wrong and first[1] > 0):
        raise RuntimeError("Failed initialization, reversal or continuation check")
    write_json(OUT / "pilot.json", report)


def train(resume=False, half=False):
    rows = nano.training_rows()[:256]
    info = identity()
    if json.loads((OUT / "pilot.json").read_text())["identity"] != info:
        raise ValueError("Pilot and training settings differ")
    latest = OUT / "latest.json"
    folder = None
    trace = []
    if resume:
        state = json.loads(latest.read_text())
        folder = OUT / str(state["step"])
        if state["identity"] != info or any(
            sha(folder / k) != v for k, v in state["hashes"].items()
        ):
            raise ValueError("Changed run or checkpoint")
        trace = state["trace"]
    elif latest.exists():
        raise ValueError("Existing run, use resume")
    model = network(folder / "adapter.safetensors" if folder else None)
    opt = optimizer(folder)
    before = {
        k: id(v) for k, v in tree_flatten(model.parameters()) if ".lora_" not in k
    }
    jsonl(OUT / "train-ids.jsonl", ({"id": r["id"]} for r in rows))
    for i in range(len(trace), 64):
        start = time.perf_counter()
        batch = nano.make_batch(model, rows[4 * i : 4 * i + 4])
        value, grad = nano.step(model, opt, batch)
        trace.append(
            {
                "step": i + 1,
                "loss": value,
                "grad_norm": grad,
                "seconds": time.perf_counter() - start,
                "tokens": int(batch[-1].sum().item()),
            }
        )
        elapsed = sum(t["seconds"] for t in trace)
        if i == 7:
            print("Forecast", elapsed * 8, "seconds", flush=True)
            if elapsed * 8 > 360:
                raise RuntimeError("Training projection above budget")
        if (i + 1) % 16 == 0:
            now = {
                k: id(v)
                for k, v in tree_flatten(model.parameters())
                if ".lora_" not in k
            }
            if now != before:
                raise ValueError("Original parameters replaced")
            folder = OUT / str(i + 1)
            hashes = nano.save(folder, model, opt)
            state = {
                "step": i + 1,
                "identity": info,
                "trace": trace,
                "hashes": hashes,
                "frozen_objects": len(before),
                "audio_seconds": sum(r["samples"] for r in rows[: 4 * i + 4]) / 16000,
                "peak_mlx": mx.get_peak_memory(),
                "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            write_json(folder / "state.json", state)
            write_json(latest, state)
            print("step", i + 1, round(elapsed, 2), value, flush=True)
        if half and i == 31:
            return


def chosen():
    decision = json.loads((OUT / "choice.json").read_text())
    if (
        sha(ADAPTER) != decision["adapter"]
        or decision["identity"] != identity()
        or sha(OUT / "dev.json") != decision["dev"]
        or decision["strength"] not in (0.25, 1.0)
    ):
        raise ValueError("Changed frozen decision")
    return decision["strength"]


def silent(wave):
    return np.max(np.abs(wave), initial=0.0) <= 1 / 32768


def transcribe(model, wave, lang, guard=True):
    if guard and silent(wave):
        return ""
    return nano.predict(model, wave, lang)


def diagnostics(model, strength):
    clips = {f"zero_{n}": np.zeros(n, np.float32) for n in [1600, 16000, 80000]}
    clips["tone"] = (0.001 * np.sin(np.arange(16000) * 2 * np.pi * 120 / 16000)).astype(
        np.float32
    )
    clips["noise"] = (
        np.random.default_rng(SEED).normal(0, 0.001, 16000).astype(np.float32)
    )
    report = {}
    for name, scale in [("base", 0), ("adapted", strength)]:
        switch(model, scale)
        report[name] = {}
        for key, wave in clips.items():
            raw = transcribe(model, wave, "auto", False)
            report[name][key] = {"raw": raw, "guarded": "" if silent(wave) else raw}
    return report


def evaluate(split):
    if split == "dev":
        state = json.loads((OUT / "64/state.json").read_text())
        if (
            state["identity"] != identity()
            or sha(ADAPTER) != state["hashes"]["adapter.safetensors"]
        ):
            raise ValueError("Changed adapter")
        arms = {"base": 0, "quarter": 0.25, "full": 1.0}
    else:
        arms = {"base": 0, "adapted": chosen()}
    model, ms = timer(network, ADAPTER)
    warm = nano.training_rows()[0]
    for scale in arms.values():
        switch(model, scale)
        transcribe(model, sound(warm), "pt")
    results = []
    for i, row in enumerate(select(split)):
        wave = sound(row)
        record = {
            k: row[k]
            for k in (
                "id",
                "speaker",
                "language",
                "text",
                "samples",
                "pcm_sha256",
                "wav",
            )
        }
        record["blocked"] = bool(silent(wave))
        order = list(arms)
        pos = (i // 2 + i % 2) % len(order)
        for name in order[pos:] + order[:pos]:
            switch(model, arms[name])
            text, t = timer(transcribe, model, wave, row["language"])
            record[name] = {"text": text, "ms": t, **metrics(row["text"], text)}
        results.append(record)
        if i % 20 == 0:
            print(split, i, flush=True)
    file = OUT / f"{split}.jsonl"
    jsonl(file, results)
    report = {
        "arms": arms,
        "load_ms": ms,
        "raw": sha(file),
        "peak_mlx": mx.get_peak_memory(),
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    for lang in ["pt", "en"]:
        group = [r for r in results if r["language"] == lang]
        report[lang] = {k: summary(group, k) for k in arms}
        report[lang]["blocked"] = sum(r["blocked"] for r in group)
        if split == "holdout":
            report[lang]["paired"] = paired(group, "base", "adapted")
    if split == "holdout":
        write_json(OUT / "silence.json", diagnostics(model, arms["adapted"]))
    write_json(OUT / f"{split}.json", report)
    if split == "dev":
        winner = min(
            ["quarter", "full"],
            key=lambda k: report["pt"][k]["wer"] + report["en"][k]["wer"],
        )
        write_json(
            OUT / "choice.json",
            {
                "adapter": sha(ADAPTER),
                "strength": arms[winner],
                "identity": identity(),
                "dev": sha(OUT / "dev.json"),
            },
        )
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["pilot", "train", "resume", "dev", "holdout", "transcribe"]
    )
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--audio")
    parser.add_argument("--language", choices=["pt", "en", "auto"], default="auto")
    args = parser.parse_args()
    verify()
    if args.action == "pilot":
        pilot()
    elif args.action in ("train", "resume"):
        train(args.action == "resume", args.half)
    elif args.action in ("dev", "holdout"):
        evaluate(args.action)
    else:
        if not args.audio:
            parser.error("Expected --audio")
        wave, hz = sf.read(args.audio, dtype="float32")
        if (
            hz != 16000
            or wave.ndim != 1
            or not np.isfinite(wave).all()
            or not 0 < len(wave) <= 35 * 16000
        ):
            parser.error("Need 16 kHz mono audio, at most 35 seconds")
        strength = 0 if args.base else chosen()
        model = network(None if args.base else ADAPTER)
        switch(model, strength)
        print(transcribe(model, wave, args.language))
