"""Recheck the realized PCM and transcripts against the private exclusion archive."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pack
from curate import Block, fingerprint
from tokenizers import Tokenizer


def run(archive, work, out):
    paths = pack.verify(out)
    block = Block()
    block.populate(archive, work)
    tokenizer = Tokenizer.from_file(str(archive / "large/base/tokenizer.json"))
    lookup = defaultdict(set)
    for r in pack.load(pack.INDEX):
        lookup[r["asset"]].add(r["row"])
    metadata = {}
    for asset, selected in lookup.items():
        for r in pack.labels(work / "raw", asset):
            if r["row"] in selected:
                metadata[asset, r["row"]] = r
    known = {
        "source_ids": len(block.names),
        "text_keys": len(block.texts),
        "pcm_digests": len(block.audio),
        "fleurs_prompts": len(block.groups),
    }
    hits = Counter()
    within = Block()
    seen_groups = defaultdict(set)
    counts = Counter()
    tokens = Counter()
    measures = defaultdict(list)
    with (out / "audio.pcm").open("rb") as f:
        it = iter(pack.load(pack.INDEX))
        for split in pack.SPLITS:
            for r in pack.load(out / f"{split}.jsonl"):
                locked = next(it)
                row = metadata[locked["asset"], locked["row"]]
                pcm = f.read(r["samples"] * 2)
                if r["normalized"] != row["normalized"]:
                    raise ValueError(f"Changed transcript at {r['id']}")
                hits["known_prior_id_hits"] += int(row["uid"] in block.names)
                if row["source"] == "ami":
                    hits["non_scenario_ami"] += int(row["group"][1] != "S")
                if row["source"] == "fleurs":
                    hits["known_prior_fleurs_prompts"] += int(
                        row["group"] in block.groups
                    )
                    seen_groups[split].add(row["group"])
                fp = fingerprint(pcm)
                for prefix, guard in (("known_prior", block), ("within_pack", within)):
                    hits[prefix + "_text_hits"] += int(
                        guard.text_conflict(r["normalized"]) is not None
                    )
                    hits[prefix + "_pcm_hits"] += int(
                        guard.audio_conflict(r["sha256"], fp) is not None
                    )
                within.ban_text(r["normalized"])
                within.ban_pcm(r["sha256"], fp)
                ids = tokenizer.encode(r["normalized"], add_special_tokens=False).ids
                if len(ids) > 160 or tokenizer.decode(ids) != r["normalized"]:
                    raise ValueError(f"Bad tokens at {r['id']}")
                x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
                measures["rms_dbfs"].append(float(10 * np.log10(np.mean(x * x))))
                measures["chars_per_second"].append(
                    len(r["normalized"]) * pack.RATE / len(x)
                )
                measures["clip_seconds"].append(len(x) / pack.RATE)
                measures["bpe_tokens"].append(len(ids))
                tokens[f"{split}/{r['language']}"] += len(ids)
                counts[f"{split}/{r['language']}"] += 1
    hits["repeated_fleurs_prompts_across_splits"] = len(
        seen_groups["dev"] & seen_groups["train"]
    )
    if sum(hits.values()):
        raise ValueError(f"Contamination detected: {dict(hits)}")
    for split in pack.SPLITS:
        if (
            counts[f"{split}/pt"] != counts[f"{split}/en"]
            or sum(counts[f"{split}/{s}"] for s in ("en", "pt")) % 32
        ):
            raise ValueError(f"Unbalanced split {split}")
    return {
        "files": {k: pack.checksum(out / k) for k in paths},
        "counts": counts,
        "target_tokens": tokens,
        "fleurs_prompts": {s: len(v) for s, v in seen_groups.items()},
        "distribution": {
            k: {
                f"p{q}": round(float(np.percentile(v, q)), 4)
                for q in (0, 5, 50, 95, 100)
            }
            for k, v in measures.items()
        },
        "exclusion_set": known,
        "hits": hits,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    result = run(args.archive, args.work, args.out)
    pack.save_json(args.report, result)
    print("Exclusion audit passed", dict(result["counts"]))


if __name__ == "__main__":
    main()
