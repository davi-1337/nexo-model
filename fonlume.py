"""Fetch pinned LoRA files or preview short dictation on Apple Silicon."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
ROOT = Path(__file__).resolve().parent
MODELS = {
    "edit": (
        "davia1337/Fonlume-2-Edit-3B",
        {
            "adapters.safetensors": "3abd6edb6ec58da8096181b5243c1d725a8913e4b63965c5ddb48b89af9608dd",
            "adapter_config.json": "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee",
        },
    ),
    "compose": (
        "davia1337/Fonlume-3-Compose-3B",
        {
            "adapters.safetensors": "ba51944888d335d83a9ec63f49a0d2f6bf59cc23850e910cae6ab7ccf93a6d6e",
            "adapter_config.json": "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee",
        },
    ),
    "refine": (
        "davia1337/Fonlume-3-Refine-3B",
        {
            "adapters.safetensors": "9ad89364adf439e8c997fce4c0bf5957a0e76b191dd54bb2d7670f1bb8084578",
            "adapter_config.json": "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee",
        },
    ),
    "scale": (
        "davia1337/Fonlume-3-Scale-3B",
        {
            "adapters.safetensors": "41ede7e79e85d6734e07d7a3938c1b527ab3dd9e397b20d2ff6559a5566f4cee",
            "adapter_config.json": "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee",
        },
    ),
    "context": (
        "davia1337/Fonlume-3-Context-3B",
        {
            "adapters.safetensors": "930a1ffab117f2ed8d7e26109c1c6e2c440a5211dab87201363653996de39b0c",
            "adapter_config.json": "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee",
        },
    ),
    "fieldedit": (
        "davia1337/Fonlume-3-Field-3B",
        {
            "adapters.safetensors": "6467d422d3a27e7e0fa8abe2a4c7c531387296edee0f5c065c537250bbae98d0",
            "adapter_config.json": "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee",
        },
    ),
    "robust": (
        "davia1337/Fonlume-3-Robust-2B",
        {
            "adapter.safetensors": "f1b4780bc40c02cb7d07970b8df8eb5a044538014d4183b4d1d0dd762e451785",
        },
    ),
    "fieldvoice": (
        "davia1337/Fonlume-3-Field-2B",
        {
            "adapter.safetensors": "d0f7c01414295b5e67a9521dc25e5778865b70952bcc01dc6c1be359d67d58f8",
        },
    ),
    "voice": (
        "davia1337/Fonlume-3-ASR-2B",
        {
            "adapter.safetensors": "344f57f104cb7b64791c11437f79d266b580a1109ccb454b2cfeb2c2bb568e5b"
        },
    ),
    "asr": (
        "davia1337/Fonlume-2-ASR-2B",
        {
            "adapter.safetensors": "9db26e51b43f1a5fc5c36872f64401baa1b14b688b9d69bae718220efba99276",
        },
    ),
}


def validate(folder, files):
    for name, digest in files.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong adapter file {name}")
    if {p.name for p in folder.glob("*.safetensors")} != {
        n for n in files if n.endswith(".safetensors")
    }:
        raise ValueError("Unexpected weights in adapter directory")


def fetch(kind, revision, folder):
    from huggingface_hub import hf_hub_download

    repo, files = MODELS[kind]
    if revision is None:
        revision = json.loads((ROOT / "research/release.json").read_text())[kind]
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected immutable Hub commit")
    for name in [
        *files,
        "LICENSE",
        "NOTICE",
        "manifest.json",
        "README.md",
        "SHA256SUMS",
    ]:
        hf_hub_download(
            repo, filename=name, revision=revision, token=False, local_dir=folder
        )
    validate(folder, files)
    print("Verified", repo, revision)


def listen(folder, path, language, base, strength=0.25):
    import numpy as np
    import soundfile as sf

    sys.path.insert(0, str(ROOT / "lab/large"))
    from large import network, switch, transcribe, verify

    with sf.SoundFile(path) as audio:
        if (
            audio.channels != 1
            or audio.samplerate != 16000
            or not 1 <= len(audio) <= 35 * 16000
        ):
            raise ValueError("Use 16 kHz mono audio up to 35 s")
        wave = audio.read(dtype="float32")
    if not np.isfinite(wave).all():
        raise ValueError("Invalid samples")
    verify()
    m = network(None if base else folder / "adapter.safetensors")
    switch(m, 0.0 if base else strength)
    print(transcribe(m, wave, language))


def edit(folder, serial, base, raw, mode="n2"):
    from v2edit import nanbeige as n
    from v2edit.lookahead import preview
    from v2edit.review import review

    n.verify()
    n.PROFILES["tuned"] = (n.BASE, folder)
    n.DIGEST = MODELS["edit" if mode == "n2" else mode][1]["adapters.safetensors"]
    m, t = n.open_model("base" if base else "tuned")
    decode = n.suggest if serial else preview
    for line in sys.stdin:
        source = line.rstrip("\n")
        if mode != "n2":
            from v2edit.compose import compose

            answer = compose(m, t, source, serial)
            answer["model"] = MODELS[mode][0] if not base else "Nanbeige/Nanbeige4.3-3B"
            print(json.dumps(answer, ensure_ascii=False), flush=True)
            continue
        text = decode(m, t, source)
        print(
            json.dumps(
                {"source": source, "suggestion": text, "review": True, "reason": "raw"}
                if raw
                else review(source, text),
                ensure_ascii=False,
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("kind", choices=MODELS)
    get.add_argument("--revision")
    listen_cmd = sub.add_parser("asr")
    listen_cmd.add_argument("audio", type=Path)
    listen_cmd.add_argument("--voice", choices=["s3", "s6", "s7", "s8"], default="s3")
    listen_cmd.add_argument("--language", choices=["auto", "pt", "en"], default="auto")
    text_cmd = sub.add_parser("edit")
    text_cmd.add_argument(
        "--mode",
        choices=["compose", "refine", "scale", "context", "fieldedit", "n2"],
        default="n2",
    )
    text_cmd.add_argument("--serial", action="store_true")
    text_cmd.add_argument(
        "--raw",
        action="store_true",
        help="Show the candidate before conservative review checks",
    )
    for cmd in (listen_cmd, text_cmd):
        cmd.add_argument("--base", action="store_true")
    for cmd in (get, listen_cmd, text_cmd):
        cmd.add_argument("--adapter", type=Path)
    args = p.parse_args()
    kind = args.kind if args.action == "fetch" else args.action
    if args.action == "edit" and args.mode != "n2":
        kind = args.mode
    if args.action == "asr":
        kind = {"s3": "asr", "s6": "voice", "s7": "robust", "s8": "fieldvoice"}[
            args.voice
        ]
    folder = args.adapter or ROOT / ".local/v2/released" / kind
    if args.action == "fetch":
        return fetch(kind, args.revision, folder)
    if not args.base:
        validate(folder, MODELS[kind][1])
    if Path.cwd().resolve() != ROOT:
        p.error("Run from the nexo-model root")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "asr":
        return listen(
            folder,
            args.audio,
            args.language,
            args.base,
            0.25 if args.voice == "s3" else 1.0,
        )
    edit(folder, args.serial, args.base, args.raw, args.mode)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # The terminal also sends SIGINT to the parent recording loop.
        raise SystemExit(130) from None
