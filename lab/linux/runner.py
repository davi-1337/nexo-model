"""Small, offline launcher and portable checkpoint bundles for v2edit."""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from v2edit import base

CORPUS = Path(".local/v2/corpus")
DATA = ("train", "barali-aux", "dev", "barali-dev")
HEADS = ("selected", "contextual")
EXPORT = (
    "report.json",
    *(
        f"{head}/{file}"
        for head in HEADS
        for file in ("model.safetensors", "config.json")
    ),
)
BRANCHES = tuple(
    f"{group}/{model}/{name}"
    for group in ("strict", "expanded")
    for model in ("lexical", "context")
    for name in ("warm", "supervised", "reward")
)
STATES = tuple(path + ext for path in BRANCHES for ext in (".json", ".pt"))
MANIFEST = "9daf9c99a8f285b117adba32bdd0df1951c3fe41e7dee9392c29ac13268699b8"


def folder(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) or name in {
        "env",
        "base",
    }:
        raise ValueError("Expected one plain run name")
    p = base.ROOT / name
    if p.is_symlink():
        raise ValueError("Refusing a linked run directory")
    return p


def doctor(device):
    import torch

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12")
    packages = {}
    for pin in Path("v2edit/requirements.txt").read_text().splitlines():
        pkg, want = pin.strip().split("==")
        actual = version(pkg)
        if actual.split("+")[0] != want:
            raise RuntimeError(f"{pkg} version drift: {actual} != {want}")
        packages[pkg] = actual
    result = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "free_GiB": round(shutil.disk_usage(".").free / 2**30, 2),
        "encoder": device,
        "head": "cpu",
        "packages": packages,
        "torch_cuda": torch.version.cuda,
    }
    if "SC_PHYS_PAGES" in os.sysconf_names:
        result["host_RAM_GiB"] = round(
            os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 2
        )
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. No CPU fallback.")
        if shutil.which("nvidia-smi"):
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )
            result["driver_versions"] = sorted(set(output.stdout.splitlines()))
        gpu = torch.cuda.get_device_properties(0)
        result.update(
            gpu=gpu.name,
            vram_GiB=round(gpu.total_memory / 2**30, 2),
            capability=torch.cuda.get_device_capability(0),
        )
    x = torch.ones((4, 4), device=device)
    if (x @ x).sum().item() != 64:
        raise RuntimeError("Device arithmetic failed")
    print(json.dumps(result, sort_keys=True), flush=True)


def preflight():
    manifest = CORPUS / "manifest.json"
    if base.sha(manifest) != MANIFEST:
        raise ValueError("Unexpected text corpus manifest")
    files = json.loads(manifest.read_text())["files"]
    for name in DATA:
        if base.sha(CORPUS / (name + ".jsonl")) != files[name]["sha256"]:
            raise ValueError("Corpus changed: " + name)
    base.verify()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config(run):
    report = read_json(run / "report.json")
    if report["base"] != base.REV:
        raise ValueError("Wrong encoder revision")
    for head in HEADS:
        cfg = read_json(run / head / "config.json")
        if cfg != report[head] or cfg["sha256"] != base.sha(
            run / head / "model.safetensors"
        ):
            raise ValueError(f"Inconsistent {head} weights or configuration")
    return report


def check(run, device):
    import torch

    from v2edit.model import Editor
    from v2edit.train import read

    torch.set_num_threads(3)
    preflight()
    info = config(run)
    for name in DATA:
        if base.sha(CORPUS / (name + ".jsonl")) != info["data"][name]:
            raise ValueError("Run data mismatch")
    for name, digest in info["code"].items():
        if name not in {
            "cleanup.py",
            "edit_actions.py",
            "base.py",
            "actions.py",
            "train.py",
            "metrics.py",
            "model.py",
        }:
            raise ValueError("Unexpected source")
        path = (
            Path(name)
            if name in {"cleanup.py", "edit_actions.py"}
            else Path("v2edit") / name
        )
        if base.sha(path) != digest:
            raise ValueError("Run code mismatch")
    examples = read("dev")
    from v2edit.actions import choices
    from v2edit.metrics import score

    # Include nontrivial and bypassed cases. Do not consult the independent test set.
    sample = [
        next(
            row
            for row in examples
            if row["lang"] == lang and (len(choices(row["input"])) > 1) == active
        )
        for lang in ("pt", "en", "mixed")
        for active in (False, True)
    ]
    for head in HEADS:
        model = Editor(run / head, device)
        preds = [model(r["input"]) for r in sample]
        if any(not p.strip() for p in preds) or preds != [
            model(r["input"]) for r in sample
        ]:
            raise RuntimeError(f"Empty or unstable result: {head}")
        print(head, json.dumps(score(sample, preds), sort_keys=True))


def states(run):
    names = []
    for prefix in BRANCHES:
        ckpt = run / (prefix + ".pt")
        if not ckpt.exists():
            continue
        curve = run / (prefix + ".json")
        if not curve.is_file() or not read_json(curve):
            raise ValueError("Missing epoch curve for " + prefix)
        names.extend([prefix + ".pt", prefix + ".json"])
    if not names:
        raise ValueError("No completed training epoch found")
    return names


def anonymize(member):
    member.uname = member.gname = ""
    member.uid = member.gid = member.mtime = 0
    member.mode = 0o600
    member.pax_headers = {}
    return member


def bundle(run, path, kind):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if kind == "export":
        config(run)
        files = EXPORT
    else:
        files = states(run)
    for name in files:
        member = run / name
        if (
            not member.is_file()
            or member.is_symlink()
            or member.resolve() != run.resolve() / name
        ):
            raise ValueError("Expected a regular file in the run")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "bundle.tar.gz"
        with tarfile.open(tmp, "w:gz") as tar:
            for name in files:
                tar.add(run / name, arcname=name, recursive=False, filter=anonymize)
        os.link(tmp, path)
    print(base.sha(path), path)


def unpack(path, digest, destination=None):
    """Check the digest obtained independently on the training host. Never extract links."""
    if base.sha(path) != digest:
        raise ValueError("Archive checksum mismatch")
    if destination is not None:
        if destination.exists():
            raise FileExistsError("Restore into an unused run")
        destination.parent.mkdir(parents=True, exist_ok=True)
    staging_root = destination.parent if destination is not None else path.parent
    with tempfile.TemporaryDirectory(dir=staging_root) as staging:
        work = Path(staging) / "verified"
        work.mkdir()
        names = set()
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                if (
                    member.name not in (*EXPORT, *STATES)
                    or member.name in names
                    or not member.isfile()
                    or not 0 < member.size <= 16 * 1024**2
                ):
                    raise ValueError("Invalid archive entry")
                names.add(member.name)
                out = work / member.name
                out.parent.mkdir(exist_ok=True, parents=True)
                with tar.extractfile(member) as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        if names == set(EXPORT):
            config(work)
            if destination is not None:
                raise ValueError("Use a snapshot, not an inference export, to resume")
            print("Verified inference archive")
        elif names <= set(STATES) and set(states(work)) == names:
            if destination is not None:
                work.rename(destination)
            print("Verified checkpoint pairs", len(names) // 2)
        else:
            raise ValueError("Incomplete bundle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("doctor")
    for name in ("start", "resume", "check", "snapshot", "export", "verify", "restore"):
        p = commands.add_parser(name)
        if name != "verify":
            p.add_argument("run")
        if name in ("start", "resume"):
            p.add_argument("--seed", type=int, default=214)
            p.add_argument("--fit-veto", action="store_true")
        if name in ("snapshot", "export", "verify", "restore"):
            p.add_argument("path", type=Path)
        if name in ("verify", "restore"):
            p.add_argument("sha256")
    args = parser.parse_args()
    if args.action == "verify":
        return unpack(args.path, args.sha256)
    if args.action == "doctor":
        return doctor(args.device)
    run = folder(args.run)
    if args.action == "restore":
        return unpack(args.path, args.sha256, run)
    if args.action in ("snapshot", "export"):
        return bundle(run, args.path, args.action)
    doctor(args.device)
    if args.action == "check":
        return check(run, args.device)
    preflight()
    if args.action == "start":
        run.mkdir(parents=True, exist_ok=False)
    else:
        states(run)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "v2edit.train",
        "--run",
        args.run,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
    ]
    if args.fit_veto:
        cmd.append("--fit-veto")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    os.chdir(REPO)
    main()
