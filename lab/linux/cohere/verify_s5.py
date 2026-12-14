"""Audit S5's training report and adapter without inference, network or GPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[2] / ".local/v2"
NATIVE = {
    "model.safetensors": "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
    "config.json": "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
    "processor_config.json": "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(path, expected):
    if digest(path) != expected:
        raise ValueError("Adapter checksum mismatch")
    params = load_file(path)
    shapes = {
        f"model.decoder.layers.{i}.encoder_attn.{q}_proj.lora_{side}": shape
        for i in range(8)
        for q in ("q", "v")
        for side, shape in (("a", (1024, 4)), ("b", (4, 1024)))
    }
    if {k: p.shape for k, p in params.items()} != shapes:
        raise ValueError("Wrong update layout")
    for name, p in params.items():
        if p.dtype != np.float32 or not np.all(np.isfinite(p)) or not np.any(p):
            raise ValueError(f"Invalid or unchanged tensor {name}")
    return len(params)


def audit(folder):
    state = json.loads((folder / "report.json").read_text())
    expected = {
        "study": "S5",
        "seed": 505,
        "lr": 0.00015,
        "alpha": 8,
        "rank": 4,
        "snr_db": [9, 13, 18, 24],
        "step": 64,
        "batch_size": 4,
        "trainable": 131072,
        "examples_by_language": {"pt": 128, "en": 128},
        "audio_samples": 56761761,
        "weights": {"clean_kl": 0.2, "noise_kl": 0.6, "confirmed_ce": 0.2},
        "sha256": NATIVE,
        "script_sha256": digest(HERE / "train_s5.py"),
        "train_sha256": digest(HERE / "train.py"),
        "manifest_sha256": "0138d56c49b79d8eadfcfed0648ba22e0d4f72619e2d6a4a0566235a6cc921ea",
    }
    for key, value in expected.items():
        if state[key] != value:
            raise ValueError(f"Unexpected {key}")
    steps = state["trace"]
    if len(steps) != 64 or sum(r["tokens"] for r in steps) != 12865:
        raise ValueError("Incomplete training")
    for i, row in enumerate(steps, 1):
        loss = sum(w * row[k] for k, w in expected["weights"].items())
        if (
            row["step"] != i
            or not all(math.isfinite(v) for v in row.values())
            or not math.isclose(loss, row["loss"], rel_tol=1e-5, abs_tol=1e-7)
        ):
            raise ValueError("Inconsistent trace")
        if (
            not 0 <= row["confirmed"] <= row["tokens"] - 8
            or row["grad_norm"] <= 0
            or row["seconds"] <= 0
        ):
            raise ValueError("Bad mask, timing or gradient")
    final = "adapter.safetensors"
    half = "step32.safetensors"
    hashes = state["checkpoints"]
    if set(hashes) != {final, half} or hashes[final] == hashes[half]:
        raise ValueError("Invalid checkpoint list")
    checked = {final: inspect(folder / final, hashes[final])}
    if (folder / half).is_file():
        checked[half] = inspect(folder / half, hashes[half])
    return {
        "adapter": hashes[final],
        "verified_tensors": checked,
        "steps": len(steps),
        "supervised_tokens": sum(r["confirmed"] for r in steps),
        "distillation_tokens": sum(r["tokens"] for r in steps),
        "update_seconds": sum(r["seconds"] for r in steps),
        "total_seconds": state["seconds"],
        "gpu": state["gpu"],
        "peak_bytes": state["peak_bytes"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=V2 / "v3gpu/s5output")
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
