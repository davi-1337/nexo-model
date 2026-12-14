"""Copy only the two audited JSONL files and aggregate receipt into a local folder."""

import argparse
import json
import shutil
from pathlib import Path

from audit import DIGESTS, HERE, OUT, SPLITS, digest, require


def export(dest):
    manifest = json.loads((OUT / "audit.json").read_text())
    require(not any(manifest["exclusions"]["matches"].values()), "Overlap found")
    for name in ("build_pairs.py", "strict_dev.py", "scenes.txt", "audit.py"):
        require(digest(HERE / name) == manifest["recipe"][name], "Stale recipe")
    for split, source in SPLITS.items():
        require(
            digest(OUT / source)
            == DIGESTS[split]
            == manifest["splits"][split]["sha256"],
            "Stale validation",
        )
    manifest["dataset"] = "davia1337/Fonlume-3-Bilingual-102K"
    manifest["schema"] = {
        k: "string" for k in ("id", "lang", "input", "target", "family", "origin")
    }
    (dest / "data").mkdir(exist_ok=True, parents=True)
    for split, source in SPLITS.items():
        path = dest / "data" / (split + ".jsonl")
        if not path.exists():
            shutil.copyfile(OUT / source, path)
        require(digest(path) == DIGESTS[split], "Unexpected release bytes")
        manifest["splits"][split].update(
            path=str(path.relative_to(dest)), bytes=path.stat().st_size
        )
    receipt = dest / "manifest.json"
    content = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if receipt.exists():
        require(receipt.read_text() == content, "Different manifest exists")
    else:
        receipt.write_text(content)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT.parent / "hub3/bilingual")
    args = parser.parse_args()
    export(args.out)
    print("Verified both splits in", args.out)
