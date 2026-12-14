"""Paired S8 and base transfer evaluation on the unchanged S4 conversation slices.

Run .local/v2/nano/env/bin/python -B lab/asrbench/transfer_s8.py from the repo.
No individual references, audio, hypotheses or per-recording data are saved.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import bench
import numpy as np
import transfer_s7 as s7
from bench import HERE, LOCAL, sha
from verify import ensure

from corpus import norm

S8 = LOCAL / "v3field/s8output"
LOCK = {
    "adapter.safetensors": "d0f7c01414295b5e67a9521dc25e5778865b70952bcc01dc6c1be359d67d58f8",
    "report.json": "c79399f6de7c9ebdb256050740a3b80b85f73eece82dccbaa0af0807ec2d0c92",
    "train.jsonl": "4243b36cc81158debb8ed1f2da9254bc87ba593f046db9cd8c892afda256b442",
}
S7_RUNNER = "33742231b81daf59f00a23d30b45e0f5ebed516ae35a85f561db0a4ca625c33a"
ARMS = {"base": 0.0, "s8": 1.0}


def check():
    ensure(sha(Path(s7.__file__)) == S7_RUNNER, "S7 protocol changed")
    prior = s7.check()
    for name, digest in LOCK.items():
        ensure(sha(S8 / name) == digest, "S8 file changed")
    r = s7.load(S8 / "report.json")
    ensure(
        r["study"] == "S8"
        and r["complete"] is True
        and r["step"] == 47
        and len(set(r["replicas"])) == 1
        and len(r["replicas"]) == 8
        and r["sha256"]["model.safetensors"] == s7.TORCH_SHA
        and r["initial"] == s7.LOCK["adapter.safetensors"]
        and r["manifest_sha256"] == LOCK["train.jsonl"]
        and r["checkpoints"]["adapter.safetensors"] == LOCK["adapter.safetensors"]
        and r["selection"] == sha(LOCAL / "field/voices.jsonl")
        and r["s7_sha256"] == s7.load(s7.S7 / "report.json")["script_sha256"],
        "Inconsistent S7 to S8 training chain",
    )
    return prior


def overlap():
    from external import edacc, nurc

    matches = {}
    for name, folder, size, scale in (
        ("s7", s7.S7, 32768, 32768),
        ("s8", S8, 1504, 32512),
    ):
        pcm, texts = set(), set()
        counts = Counter()
        with (folder / "train.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                ensure(row["split"] == "train", "Unexpected training split")
                pcm.add(row["sha256"])
                texts.add(norm(row["normalized"]))
                counts[row["language"]] += 1
        ensure(
            len(pcm) == size and counts == {"pt": size // 2, "en": size // 2},
            "Training count",
        )
        matches[name] = (scale, pcm, texts)
    hits = {
        k: {g: {"pcm": 0, "normalized_reference": 0} for g in s7.TRANSFER}
        for k in matches
    }
    for source in (nurc, edacc):
        for group, _, wave, ref in source():
            for name, (scale, pcm, texts) in matches.items():
                data = np.rint(wave * scale).astype("<i2").tobytes()
                hits[name][group]["pcm"] += int(hashlib.sha256(data).hexdigest() in pcm)
                hits[name][group]["normalized_reference"] += int(norm(ref) in texts)
    return hits


def main():
    prior = check()
    from large import network, switch, transcribe

    from external import EDACC_SHA, NURC_SHA

    matches = overlap()
    print("Training matches", matches, flush=True)
    model = network(S8 / "adapter.safetensors")
    ensure(
        sha(bench.DATA / "manifest.jsonl") == bench.CORPUS, "Warmup manifest changed"
    )
    warm = bench.sound(bench.sample(bench.load_rows(), "train", "pt", 1)[0])
    for strength in ARMS.values():
        switch(model, strength)
        transcribe(model, warm, "pt")
    rows = []
    original = bench.ARMS
    try:
        bench.ARMS = ARMS
        for row in bench.transfer(model):
            rows.append(row)
            if len(rows) % 25 == 0:
                print("Paired clips", len(rows), flush=True)
    finally:
        bench.ARMS = original
    report = {
        "run": {
            "s7_sha256": s7.LOCK,
            "s8_sha256": LOCK,
            "script_sha256": sha(Path(__file__)),
            "s7_runner_sha256": S7_RUNNER,
            "s4_sha256": s7.S4_SHA,
            "runtime": prior["run"]["runtime"],
            "mlx_6bit_sha256": bench.BASE,
            "tarsila_sha256": NURC_SHA,
            "edacc_sha256": EDACC_SHA,
            "training_matches": matches,
            "strengths": ARMS,
            "method": "Fresh paired MLX decoding, alternating order, known language, greedy verbatim, 112-token limit, digital silence gate. Corpus WER and CER are fractions.",
            "limitations": "Repeated S4 diagnostic slices. First 100 NURC-SP clips from Tarsila-ASR and 16 turns per participant in one EdAcc session. Neither slice measures general accent coverage. PCM checks use each training scale. They cannot rule out other resamplings, near duplicates or upstream exposure.",
        },
        "conversations": {},
    }
    ensure(len(rows) == sum(s7.TRANSFER.values()), "Incomplete run")
    for key, n in s7.TRANSFER.items():
        subset = [r for r in rows if r["suite"] == key]
        ensure(len({r["index"] for r in subset}) == len(subset) == n, "Wrong slice")
        # Only the S8 and base paths ran. Adapt the S7 scorer's input field name.
        result = s7.group(
            [dict(r, s7=r["s8"]) for r in subset], prior["conversations"][key]
        )
        result["s8"] = result.pop("s7")
        result["s8_minus_base"] = result.pop("s7_minus_base")
        report["conversations"][key] = result
        print(key, json.dumps(result), flush=True)
    bench.write_json(HERE / "results/s8-transfer.json", report)


if __name__ == "__main__":
    main()
