"""Controlled development follow-up to the frozen S1 study."""

import json
import time

import mlx.core as mx
from mlx import optimizers

from corpus import jsonl, load_rows, sample, sound, write_json
from evaluate import metrics, select, summary
from fetch import DATA, HERE, sha
from model import adapter_path, base, digest, flattened, predict
from train import init, prepare, update

OUT = DATA / "s1b"


def retrain(training, cross_only):
    model, _ = init()
    name = "lower_cross" if cross_only else "lower_all"
    if cross_only:
        for block in model.decoder.blocks:
            block.attn.freeze()
    before = digest(model, False)
    optimizer = optimizers.Adam(learning_rate=0.0001)
    trace = []
    for start in range(0, len(training), 4):
        batch = prepare(model, training[start : start + 4])
        nll, grad = update(model, optimizer, batch)
        trace.append({"loss": nll, "grad_norm": grad, "tokens": batch[-1].sum().item()})
    if before != digest(model, False):
        raise ValueError("Frozen tensors changed")
    trainable = sum(p.size for p in flattened(model).values())
    if trainable != (49152 if cross_only else 98304):
        raise ValueError("Unexpected trainable count")
    folder = OUT / name
    # Preserve zero self-attention deltas so the ordinary adapter loader can read both.
    if cross_only:
        for block in model.decoder.blocks:
            for layer in [block.attn.query, block.attn.value]:
                layer.unfreeze(recurse=False)
                layer.base.freeze()
    folder.mkdir(exist_ok=True)
    mx.save_safetensors(str(folder / "adapter.safetensors"), flattened(model))
    jsonl(folder / "steps.jsonl", trace)
    return {"trained": trainable, "adapter_sha256": sha(folder / "adapter.safetensors")}


def altered(self_weight, cross_weight):
    model = base(checkpoint=adapter_path())
    for block in model.decoder.blocks:
        for attention, scale in [
            (block.attn, self_weight),
            (block.cross_attn, cross_weight),
        ]:
            for linear in [attention.query, attention.value]:
                linear.lora_b = linear.lora_b * scale
    mx.eval(model.parameters())
    return model


def run():
    t = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    selection = [sample(rows, "train", lang, 512) for lang in ["pt", "en"]]
    training = [r for pair in zip(*selection, strict=True) for r in pair]
    prior = [
        json.loads(l)["id"]
        for l in (DATA / "s1/selection.jsonl").read_text().splitlines()
    ]
    if prior != [r["id"] for r in training]:
        raise ValueError("Changed training set")
    report = {
        "experiment": sha(HERE / "ablation.py"),
        "protocol": sha(HERE / "../../research/speech-ablation.md"),
    }
    for name in ["lower_all", "lower_cross"]:
        report[name] = retrain(training, name == "lower_cross")
        print(name, report[name], flush=True)
    records = [json.loads(l) for l in (DATA / "s1/dev.jsonl").read_text().splitlines()]
    cases = select("dev")
    for name, config in {
        "cross_only": (0, 1),
        "self_only": (1, 0),
        "quarter": (0.25, 0.25),
        "lower_all": None,
        "lower_cross": None,
    }.items():
        model = (
            altered(*config)
            if config
            else base(checkpoint=OUT / name / "adapter.safetensors")
        )
        for record, row in zip(records, cases, strict=True):
            if record["id"] != row["id"] or record["pcm_sha256"] != row["pcm_sha256"]:
                raise ValueError("Different development input")
            start = time.perf_counter()
            text = predict(model, sound(row), row["language"])
            record[name] = {
                "text": text,
                "ms": (time.perf_counter() - start) * 1000,
                **metrics(row["text"], text),
            }
        print(name, flush=True)
    for lang in ["pt", "en"]:
        subset = [r for r in records if r["language"] == lang]
        report[lang] = {}
        for name in [
            "tiny",
            "step256",
            "cross_only",
            "self_only",
            "quarter",
            "lower_all",
            "lower_cross",
        ]:
            s = summary(subset, name)
            report[lang][name] = {
                k: s[k]
                for k in ["word_edits", "words", "char_edits", "chars", "wer", "cer"]
            }
    report["peak_bytes"] = mx.get_peak_memory()
    report["seconds"] = time.perf_counter() - t
    jsonl(OUT / "dev.jsonl", records)
    write_json(OUT / "results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
