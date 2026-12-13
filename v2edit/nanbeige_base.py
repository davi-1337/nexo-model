"""Pinned MLX low-bit derivative. Ignore upstream remote Python implementations."""

from pathlib import Path

from .base import sha

REPO = "Xylolabs/Nanbeige4.3-3B-MLX-4bit"
REV = "ba34e6093c3b7342174bc1d9d10bb2f40cfec095"
BASE = Path(".local/v2/nanbeige/base")
SHA = "eeb0a2025adaa154bc4afcb72fa576fcf9d48017b9cc8a253c994fee0142a37e"
FILES = {
    "added_tokens.json": "9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf",
    "config.json": "6c8b85bfa566022441312d2339c618b310f2668146cc581596f85529bec158ff",
    "generation_config.json": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    "special_tokens_map.json": "b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0",
    "tokenizer.json": "a002676e923776f5a59d21320d667920e732000f7762fb72e6be6e911790e060",
    "tokenizer.model": "fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36",
    "tokenizer_config.json": "13dca70e89fe4d3e03d0ddde6c7750edb2726278675275d421a720be8bfba1b7",
}


def verify(folder=BASE):
    checks = dict(FILES)
    expected = SHA
    if folder != BASE:
        checks["config.json"] = (
            "2e14f879769be38ffb3d736edbf225d173a8c7afaa0c039c85663322febc1062"
        )
        import json

        expected = json.loads((folder / "compression.json").read_text())["sha256"]
    checks["model.safetensors"] = expected
    if list(folder.glob("*.safetensors")) != [folder / "model.safetensors"]:
        raise ValueError("Unexpected weights")
    for name, digest in checks.items():
        if sha(folder / name) != digest:
            raise ValueError(f"Wrong Nanbeige asset {name}")


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        REPO,
        revision=REV,
        local_dir=BASE,
        token=False,
        allow_patterns=[
            "*.json",
            "*.jinja",
            "*.safetensors",
            "*.model",
            "NOTICE",
            "LICENSE",
            "MANIFEST",
            "README.md",
        ],
    )
    verify()
