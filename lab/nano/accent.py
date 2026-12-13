"""Post-freeze check on one EdAcc conversation. Report only aggregate edit counts."""

import hashlib
import json

import soundfile as sf
from study import OUT, check, chosen, metrics, network, sha, write_json
from transfer import transcribe


def run():
    root = OUT.parent / "transfer"
    manifest = root / "manifest.jsonl"
    if (
        sha(manifest)
        != "4b1c27e076df0ff7e7fc7af83ddb8cc5fddba5bc631dca680bd780a5a8293cac"
    ):
        raise ValueError("Transfer slice changed")
    check()
    results = {}
    for label, m in [
        ("base", network(False)),
        ("adapted", network(checkpoint=chosen())),
    ]:
        groups = {}
        for row in map(json.loads, manifest.read_text().splitlines()):
            pcm, hz = sf.read(root / row["wav"], dtype="int16")
            if (
                hz != 16000
                or hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
                != row["pcm_sha256"]
            ):
                raise ValueError("Wrong PCM")
            s = transcribe(m, pcm.astype("float32") / 32768, "en")
            counts = groups.setdefault(
                row["accent"], {"n": 0, "words": 0, "word_edits": 0, "empty": 0}
            )
            v = metrics(row["normalized"], s)
            counts["n"] += 1
            for k in ("words", "word_edits", "empty"):
                counts[k] += v[k]
        for v in groups.values():
            v["wer"] = v["word_edits"] / v["words"]
        results[label] = groups
    write_json(OUT / "accent.json", results)
    print(results)


if __name__ == "__main__":
    run()
