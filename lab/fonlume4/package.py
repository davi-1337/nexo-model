"""Verify and package one selected FonLume 4 adapter without any base weights."""

import argparse
import json
import shutil
from pathlib import Path

from choose import choose, digest

BASES = {
    "editor": ("Nanbeige/Nanbeige4.3-3B", "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12"),
    "speech": (
        "CohereLabs/cohere-transcribe-2.0",
        "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b",
    ),
}
ACCEPT = {
    "editor": {"adapter_config.json", "adapters.safetensors", "router.safetensors"},
    "speech": {"adapter.safetensors"},
}


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    )


def checked_verifier(folder, train, dev):
    """Require the same folds, feature order, cutoff and artifact as the fit."""
    from preservation.omissions import Verifier

    artifact = folder / "omissions.json"
    log = folder / "verification-training.json"
    report = json.loads(log.read_bytes())
    model = Verifier.load(artifact)
    source = Path(__file__).resolve().parent / "preservation"
    if (
        report["format"] != 1
        or report["source_sha256"] != {"train": train, "dev": dev}
        or report["development"]["cutoff"] != model.cutoff
        or report["sha256"]
        != {
            "fit": digest(source / "fit.py"),
            "features": digest(source / "omissions.py"),
            "parameters": digest(artifact),
        }
    ):
        raise ValueError("Mismatched verifier or data splits")
    return artifact, log


def package(kind, folder, dest, verifier=None):
    if verifier and kind != "editor":
        raise ValueError("Only editors use a rewrite verifier")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose an empty output directory")
    selection = choose(kind, [folder])
    run = selection["runs"][0]
    report = json.loads((folder / "report.json").read_text())
    files = run["files"]
    if set(files) != ACCEPT[kind]:
        raise ValueError("Unexpected artifact list")
    source = folder / str(run["step"])
    repo, rev = BASES[kind]
    ident = report["identity"]
    meta = {
        "version": 4,
        "task": kind,
        "language": ["pt", "en"],
        "base_model": repo,
        "base_revision": rev,
        "trainable_parameters": run["trainable"],
        "development_sha256": selection["dev_sha256"],
        "step": run["step"],
        "development_objective": run["objective"],
        "training_sha256": run["report_sha256"],
        "files": files,
    }
    if kind == "editor":
        if ident["base"] != rev or ident["adapter"]["fine_tune_type"] != "dense_delta":
            raise ValueError("Expected the frozen Nanbeige base and dense edits")
        if json.loads((source / "adapter_config.json").read_text()) != ident["adapter"]:
            raise ValueError("Mismatched matrix policy")
        meta.update(
            architecture=ident["adapter"],
            instruction=ident["data"]["prompt"],
            train_source=ident["data"]["splits"]["train"]["source_sha256"],
            router={
                "input": "last prompt state, layer norm with eps=1e-5",
                "labels": ["keep", "edit", "empty"],
                "empty_min": 0.85,
            },
        )
    else:
        if ident["base_name"] != repo or ident.get("bridge"):
            raise ValueError("Expected the decoder-only acoustic experiment")
        meta.update(
            architecture={
                "type": "dense_delta",
                "keys": ["encoder_attn.q_proj", "encoder_attn.v_proj"],
                "num_layers": 8,
                "format": "out_in_bf16",
            },
            base_weights_sha256=ident["base"]["model.safetensors"],
            train_source=ident["data"]["train.jsonl"],
            training_views=ident["views"],
        )
    if verifier:
        artifact, log = checked_verifier(
            verifier, meta["train_source"], selection["dev_sha256"]
        )
    dest.mkdir(parents=True, exist_ok=True)
    for k, expected in sorted(files.items()):
        shutil.copyfile(source / k, dest / k)
        if digest(dest / k) != expected:
            raise ValueError("Artifact mismatch after copy")
    # Keep the full training log. It contains per-update sums and metadata only.
    destbench = dest / "benchmarks"
    destbench.mkdir(exist_ok=True)
    shutil.copyfile(folder / "report.json", destbench / "training.json")
    if digest(destbench / "training.json") != run["report_sha256"]:
        raise ValueError("Training log changed during packaging")
    if verifier:
        shutil.copyfile(artifact, dest / artifact.name)
        shutil.copyfile(log, destbench / log.name)
        meta["files"][artifact.name] = digest(dest / artifact.name)
        if (
            digest(destbench / log.name) != digest(log)
            or meta["files"][artifact.name]
            != json.loads(log.read_bytes())["sha256"]["parameters"]
        ):
            raise ValueError("Verifier changed during packaging")
        meta["verifier"] = {
            "format": 1,
            "model": artifact.name,
            "purpose": "return source on high omission risk",
            "training": "benchmarks/" + log.name,
        }
    write(dest / "manifest.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=BASES)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--verifier", type=Path, help="Output directory from preservation/fit.py"
    )
    args = parser.parse_args()
    result = package(args.kind, args.weights, args.out, args.verifier)
    print(args.kind, result["step"], result["trainable_parameters"])
