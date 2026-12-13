"""Stage or verify the exact research adapter. Does not upload or execute remote code."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

from huggingface_hub import ModelCard

from train_d import BASE, OUT, PROMPT, cleanup, digest, load, prefix

STAGE = Path(".local/d-hub")
WEIGHT = "52f33f3bda3eafc814cb70582c33f5a9c99a6549817c055a2acd2cddc561559b"
CONFIG = "4c5d985c2acb8768a13e5192e1af5b65fde2adaaa79308e5a5fdf3f1c9966cf8"
SOURCE = "52b180153c7ff0adfd4d30ae305e4a7851d61988"
BASE_MAP = "a3be135dfd4d9e7349e6a1e25a261e44c53408c7c9106a8960a50b428294063e"
FILES = {
    "README.md",
    "NOTICE",
    "LICENSE",
    "manifest.json",
    "probe.json",
    "adapter_config.json",
    "adapters.safetensors",
    "SHA256SUMS",
}
PROBE = [
    {
        "input": "I ordered five chairs, sorry, seven chairs.",
        "output": "I ordered seven chairs.",
    },
    {
        "input": "Send the note on Thursday. New line. Include the plan.",
        "output": "Send the note on Thursday. Include the plan.",
    },
    {
        "input": "Our new line of pens is selling well.",
        "output": "Our new line of pens is selling well.",
    },
]
NOTICE = """DizFIO D, experimental MLX LoRA, 2026. Original adapter under Apache-2.0.
Requires Qwen2.5-1.5B-Instruct (Qwen Team, Apache-2.0), converted to MLX int4 by mlx-community.
Base model and tokenizer are distributed separately, with revision and hashes in manifest.json.
Training pairs from Dictation Cleanup Dataset, copyright 2026 Abhishek Barali, CC BY 4.0.
https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa
https://creativecommons.org/licenses/by/4.0/
Changes: split by persona, filtered by token length, converted to chat tokens, fitted a low-rank adapter.
Training pairs, base weights and benchmark prediction files are not redistributed.
"""


def encode(item):
    return (json.dumps(item, indent=2, sort_keys=True) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def package(source):
    base_hashes = {
        p.name: digest(p)
        for p in BASE.iterdir()
        if p.is_file() and not p.name.startswith(".")
    }
    if sha(json.dumps(base_hashes, sort_keys=True).encode()) != BASE_MAP:
        raise ValueError("Unexpected base or tokenizer")
    files = {
        k: (source / k).read_bytes()
        for k in ("adapters.safetensors", "adapter_config.json")
    }
    raw = files["adapters.safetensors"]
    if sha(raw) != WEIGHT or sha(files["adapter_config.json"]) != CONFIG:
        raise ValueError("Unexpected adapter")
    tensors = json.loads(raw[8 : 8 + struct.unpack("<Q", raw[:8])[0]])
    if (
        tensors.pop("__metadata__", None)
        or len(tensors) != 32
        or any(
            not re.fullmatch(
                r"model\.layers\.2[0-7]\.self_attn\.[qv]_proj\.lora_[ab]", k
            )
            for k in tensors
        )
    ):
        raise ValueError("Unexpected tensor metadata")
    files.update(
        {
            "README.md": Path("docs/model_d.md").read_bytes(),
            "LICENSE": Path("LICENSE").read_bytes(),
            "NOTICE": NOTICE.encode(),
            "probe.json": encode(PROBE),
        }
    )
    files["manifest.json"] = encode(
        {
            "schema": 1,
            "name": "DizFIO D",
            "format": "MLX LoRA",
            "release": "research-only",
            "native_compatible": False,
            "automatic_insertion": False,
            "base": json.loads(Path("bases.json").read_text())["q25"],
            "base_hashes": base_hashes,
            "system_prompt": PROMPT,
            "probe_max_tokens": 96,
            "mlx_lm": "0.32.2",
            "source": "https://github.com/davi-1337/nexo-model/tree/" + SOURCE,
            "train": cleanup.SHA,
            "predictions_sha256": "6a4d2cea01d71dcebafecd59d73f49b9d54eb74a0c0ffd455a2d961b6ef5f534",
            "sha256": {name: sha(raw) for name, raw in files.items()},
        }
    )
    files["SHA256SUMS"] = "".join(
        sha(raw) + "  " + name + "\n" for name, raw in sorted(files.items())
    ).encode()
    card = ModelCard(files["README.md"].decode())
    if (
        card.data.license != "apache-2.0"
        or card.data.base_model != json.loads(Path("bases.json").read_text())["q25"][0]
    ):
        raise ValueError("Unexpected card metadata")
    for name, raw in files.items():
        if name != "adapters.safetensors" and re.search(
            r"(?i)/Users/|/home/|hf_[a-z0-9]{15,}|gh[pousr]_|sk-[A-Za-z0-9]{20,}|BEGIN .*PRIVATE KEY|[\w.]+@[\w.]+\.[a-z]{2,}",
            raw.decode(),
        ):
            raise ValueError("Sensitive text in " + name)
    return files


def verify(folder):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != FILES:
        raise ValueError("Unexpected file set")
    files = package(folder)
    for k, raw in files.items():
        if (folder / k).is_symlink() or (folder / k).read_bytes() != raw:
            raise ValueError("Unexpected bytes in " + k)
    return files


def smoke(folder):
    from mlx_lm import generate

    model, tok = load(str(BASE), adapter_path=str(folder))
    for row in PROBE:
        out = generate(
            model, tok, prompt=prefix(tok, row["input"]), max_tokens=96, verbose=False
        ).strip()
        if out != row["output"]:
            raise ValueError("Probe mismatch")
    print("Matched", len(PROBE), "offline probes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--folder", type=Path, default=STAGE)
    args = cli.parse_args()
    if args.build:
        if args.folder != STAGE:
            cli.error("build destination is fixed")
        payload = package(OUT)
        STAGE.mkdir(exist_ok=False)
        for name, raw in payload.items():
            (STAGE / name).write_bytes(raw)
    payload = verify(args.folder)
    print(
        "Verified", len(payload), "files, SHA256SUMS digest", sha(payload["SHA256SUMS"])
    )
    if args.smoke:
        smoke(args.folder)
