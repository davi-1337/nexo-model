"""Assemble only licensed training inputs, development pairs and the verified starting LoRA."""

import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data import PROMPT, split

from v2edit.rewrite import DATA, read, sha


def main():
    train, dev = split()
    out = Path(".local/v2/v3gpu/editor")
    out.mkdir(exist_ok=True, parents=True)
    for name in ("train", "dev", "barali-aux", "barali-dev"):
        path = DATA / (name + ".jsonl")
        assert (
            sha(path)
            == json.loads((DATA / "manifest.json").read_text())["files"][name]["sha256"]
        )
    source = Path(".local/v2/released/compose/adapters.safetensors")
    assert (
        sha(source)
        == "ba51944888d335d83a9ec63f49a0d2f6bf59cc23850e910cae6ab7ccf93a6d6e"
    )
    shutil.copyfile(source, out / "start.safetensors")
    rng = random.Random(743)
    all_train = train * 2 + read("train") + read("barali-aux")
    all_dev = dev + rng.sample(read("dev"), 36) + rng.sample(read("barali-dev"), 64)
    assert len(all_train) == 2912 and len(all_dev) == 120
    meta = {"prompt": PROMPT, "splits": {}}
    for split_name, rows in (("train", all_train), ("dev", all_dev)):
        path = out / (split_name + ".jsonl")
        with path.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                item = {"id": str(i), "input": row["input"], "target": row["target"]}
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        meta["splits"][split_name] = [len(rows), sha(path)]
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["splits"], sha(out / "config.json"))
    shutil.copyfile(ROOT / "lab/linux/nanbeige/train.py", out / "train.py")
    shutil.copyfile(
        ROOT / "lab/linux/nanbeige/requirements.txt", out / "requirements.txt"
    )
    shutil.copyfile(
        ROOT / "lab/linux/nanbeige/compose_cuda.py", out / "compose_cuda.py"
    )
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    shutil.copyfile(ROOT / ".local/v2/released/edit/NOTICE", out / "NOTICE")


if __name__ == "__main__":
    main()
