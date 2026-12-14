"""Run .local/v2/nano/env/bin/python -B lab/asrbench/transfer_s7.py offline.

Rerun both arms on the S4 conversations. Only group statistics leave memory.
"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import bench
from bench import HERE, LOCAL, ROOT, sha
from compare_s5 import S4_SHA, TORCH_SHA, TRANSFER, load
from download import verify
from evaluate import summary
from verify import ensure

from corpus import norm

S7 = LOCAL / "v3cluster/s7output"
LOCK = {
    "adapter.safetensors": "f1b4780bc40c02cb7d07970b8df8eb5a044538014d4183b4d1d0dd762e451785",
    "report.json": "af00ad023e4cc3319834f265c32be9385c26648d680c526a8416d5ce663951dd",
    "train.jsonl": "89a928292a163c186add9765af69cb564a75210dd173c758b73643ca0269bcdd",
}
ARMS = {"base": 0.0, "s7": 1.0}


def check():
    old = HERE / "results/s4.json"
    ensure(sha(old) == S4_SHA, "S4 receipt changed")
    prior = load(old)
    run = prior["run"]
    for name, digest in run["sources"].items():
        ensure(sha(ROOT / name) == digest, "S4 source changed")
    ensure(all(version(k) == v for k, v in run["runtime"].items()), "Runtime changed")
    ensure(
        sha(ROOT / "lab/large/assets.json")
        == "eb803c30d4a0698863895c432ddd688c32377b860c8896dd975d4d866f0f9730",
        "MLX lock changed",
    )
    verify()
    for name, digest in LOCK.items():
        ensure(sha(S7 / name) == digest, "S7 file changed")
    report = load(S7 / "report.json")
    ensure(
        report["complete"] is True
        and report["study"] == "S7"
        and report["step"] == 512
        and report["sha256"]["model.safetensors"] == TORCH_SHA
        and report["manifest_sha256"] == LOCK["train.jsonl"]
        and report["checkpoints"]["adapter.safetensors"] == LOCK["adapter.safetensors"],
        "Training receipt mismatch",
    )
    return prior


def overlap():
    from external import edacc, nurc

    pcm, texts = set(), set()
    with (S7 / "train.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            ensure(row["split"] == "train", "Unexpected training split")
            pcm.add(row["pcm_sha256"])
            texts.add(norm(row["normalized"]))
    ensure(len(pcm) == 32768, "Training count")
    matches = {key: {"pcm": 0, "normalized_reference": 0} for key in TRANSFER}
    for source in (nurc, edacc):
        for group, _, wave, ref in source():
            digest = hashlib.sha256((wave * 32768).astype("<i2").tobytes()).hexdigest()
            matches[group]["pcm"] += int(digest in pcm)
            matches[group]["normalized_reference"] += int(norm(ref) in texts)
    return matches


def group(rows, prior):
    result = {"clips": len(rows), "blocked": sum(r["blocked"] for r in rows)}
    for arm in ARMS:
        totals = summary([{**r, "speaker": None} for r in rows], arm)
        del totals["readers"], totals["clips"]
        result[arm] = totals
    base, s7 = (result[arm] for arm in ARMS)
    result["base_matches_s4_counts"] = all(
        base[k] == v for k, v in prior["base"].items() if isinstance(v, int)
    )
    changes = [r["s7"]["word_edits"] - r["base"]["word_edits"] for r in rows]
    result["s7_minus_base"] = {
        "improved": sum(d < 0 for d in changes),
        "tied": changes.count(0),
        "worse": sum(d > 0 for d in changes),
        "delta_wer_pp": 100 * (s7["wer"] - base["wer"]),
        "delta_cer_pp": 100 * (s7["cer"] - base["cer"]),
    }
    return result


def main():
    prior = check()
    from large import network, switch, transcribe

    from external import EDACC_SHA, NURC_SHA

    matches = overlap()
    print("Training matches", matches, flush=True)
    model = network(S7 / "adapter.safetensors")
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
        for r in bench.transfer(model):
            rows.append(r)
            if len(rows) % 25 == 0:
                print("Paired clips", len(rows), flush=True)
    finally:
        bench.ARMS = original
    report = {
        "run": {
            "s7_sha256": LOCK,
            "script_sha256": sha(Path(__file__)),
            "s4_sha256": S4_SHA,
            "runtime": prior["run"]["runtime"],
            "mlx_6bit_sha256": bench.BASE,
            "tarsila_sha256": NURC_SHA,
            "edacc_sha256": EDACC_SHA,
            "training_matches": matches,
            "strengths": ARMS,
            "method": "Fresh paired MLX decoding, alternating order, known language, greedy verbatim, 112-token limit, digital silence gate. Corpus WER and CER are fractions.",
            "limitations": "S4 regression slices. The first 100 NURC-SP clips from Tarsila-ASR and 16 turns per participant in one EdAcc session cannot represent entire accents or benchmarks. Exact training matches do not cover near duplicates or upstream pretraining.",
        },
        "conversations": {},
    }
    ensure(len(rows) == sum(TRANSFER.values()), "Incomplete run")
    for key, n in TRANSFER.items():
        subset = [r for r in rows if r["suite"] == key]
        ensure(len({r["index"] for r in subset}) == len(subset) == n, "Wrong slice")
        result = group(subset, prior["conversations"][key])
        report["conversations"][key] = result
        print(key, json.dumps(result), flush=True)
    bench.write_json(HERE / "results/s7-transfer.json", report)


if __name__ == "__main__":
    main()
