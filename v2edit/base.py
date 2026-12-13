"""Resolve a single allowlisted mmBERT snapshot without credentials."""

import hashlib
from pathlib import Path

ROOT = Path(".local/v2/edit")
BASE = ROOT / "base"
REPO = "jhu-clsp/mmBERT-small"
REV = "abc32620dd4f6ab06f5fbe905dc25f310618e09f"
CHECK = {
    "config.json": "3b0eea47c4734682370b66dbd73d655f1100387f683d7c69015f33aa1bac1be9",
    "pytorch_model.bin": "be7c9ce2af947fb5bb17a3bc919552f898c5ef4164bf0a7190cf25a0f98f85b6",
    "special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    "tokenizer.json": "197d4cc5406ee12cc50c8b5511f2393cc32d9db321545979ce041c1199178356",
    "tokenizer_config.json": "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633",
}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    for name, digest in CHECK.items():
        if sha(BASE / name) != digest:
            raise ValueError(f"Base changed: {name}")


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        REPO, revision=REV, allow_patterns=list(CHECK), local_dir=BASE, token=False
    )
    verify()
    print(REPO, REV)
