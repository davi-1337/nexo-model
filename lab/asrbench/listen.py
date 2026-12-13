"""Reconstruct a local waveform and show both previously measured transcripts."""

import argparse
import json

import soundfile as sf
from bench import (
    ARMS,
    DEST,
    add_noise,
    add_pause,
    controls,
    selected,
    sound,
    waveform_hash,
)
from score import audit_fields, trace


def main(run, suite, index, language):
    folder = DEST / run
    report = json.loads((folder / "run.json").read_text())
    audit_fields(report)
    if suite == "controls":
        kind, wave = list(controls())[index]
        key = "controls"
        record = next(
            r
            for r in trace(folder, key, report)
            if r["language"] == language
            and r["kind"] == kind
            and r["samples"] == len(wave)
        )
        print("No speech", kind, language)
        for arm in ARMS:
            print(arm, record[arm])
    else:
        record = next(
            r
            for r in trace(folder, "readings", report)
            if r["suite"] == suite and r["index"] == index
        )
        source = next(r for r in selected() if r["id"] == record["id"])
        wave = sound(source)
        if suite == "noise":
            wave = add_noise(wave, index)
        if suite == "pause":
            wave = add_pause(wave)
        if waveform_hash(wave) != record["wave"]:
            raise ValueError("Different audio")
        print("Reading", record["id"], record["language"])
        print("Reference", source["text"])
        for arm in ARMS:
            print(arm, record[arm]["text"])
    output = folder / f"{suite}-{index}.wav"
    if not output.exists():
        sf.write(output, wave, 16000, format="WAV", subtype="FLOAT")
    restored, rate = sf.read(output, dtype="float32")
    if rate != 16000 or waveform_hash(wave) != waveform_hash(restored):
        raise ValueError("Preview WAV differs from the test waveform")
    print("Preview", output.relative_to(DEST.parent.parent.parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "suite", choices=("original", "additional", "noise", "pause", "controls")
    )
    parser.add_argument(
        "index", type=int, help="Zero-based row number in the chosen suite"
    )
    parser.add_argument("--run", default="s4")
    parser.add_argument(
        "--language",
        choices=("pt", "en", "auto"),
        default="auto",
        help="Prompt for no-speech cases",
    )
    args = parser.parse_args()
    if not args.run.isalnum():
        parser.error("Invalid run name")
    count = {"controls": 12, "noise": 64, "pause": 64}.get(args.suite, 200)
    if not 0 <= args.index < count:
        parser.error(f"Use index 0 to {count - 1}")
    main(args.run, args.suite, args.index, args.language)
