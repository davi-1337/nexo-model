"""Full Dictation Cleanup public benchmark. Greedy generation, labels withheld from inference."""

import argparse
import json
import time
from pathlib import Path

import torch
import train as t
from safetensors.torch import load_file

EVAL = "cc478d515b2bea448f1e57d7efd4bf08196002384d238dbad225865ddc627cc4"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=Path("/workspace"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--candidate", choices=["c1", "c2", "c3", "c3best"], default="c2")
    args = ap.parse_args()
    wall = time.monotonic()
    root = args.directory
    work = root / "grading"
    inputs = work / "heldout-374.jsonl"
    t.verify(inputs, EVAL)
    t.BASE = root / "nanbeige"
    if args.candidate.startswith("c3"):
        report = json.loads((root / "c3/report.json").read_text())
        assert report["complete"]
        selected = (
            report["best"] if args.candidate == "c3best" else report["validation"][-1]
        )
        source = root / "c3" / str(selected["step"]) / "adapters.safetensors"
        digest = selected["sha256"]
    elif args.candidate == "c2":
        report = json.loads((root / "c2/report.json").read_text())
        assert report["complete"] and report["best"]["loss"] < report["initial"]
        best = report["best"]
        source = root / "c2" / str(best["step"]) / "adapters.safetensors"
        digest = best["sha256"]
    else:
        source = root / "compose/start.safetensors"
        digest = "ba51944888d335d83a9ec63f49a0d2f6bf59cc23850e910cae6ab7ccf93a6d6e"
    t.verify(source, digest)
    model = t.load_base()
    params = t.attach(model)
    state = load_file(str(source))
    assert params.keys() == state.keys()
    for k, v in params.items():
        v.copy_(state[k])
    model.eval()
    tok = t.tokenizer()
    tok.padding_side = "left"
    prompt = json.loads((root / "compose/config.json").read_text())["prompt"]
    samples = []
    for line in inputs.read_text().splitlines():
        r = json.loads(line)
        dialog = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": r["input"]},
        ]
        ids = tok.apply_chat_template(
            dialog, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        assert ids.count(tok.eos_token_id) == 2
        samples.append((r["id"], r["input"], ids))
    assert len(samples) == 374
    samples.sort(key=lambda x: len(x[2]))
    path = work / (args.candidate + "-predictions.jsonl")
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert row["sha256"] == digest
            done.add(row["id"])
        samples = [r for r in samples if r[0] not in done]
    start = time.monotonic()
    with path.open("a") as stream:
        for i in range(0, len(samples), args.batch):
            batch = samples[i : i + args.batch]
            width = len(batch[-1][2])
            cap = max(128, min(2048, width + 64))
            x = torch.tensor(
                [[0] * (width - len(ids)) + ids for _, _, ids in batch], device="cuda"
            )
            mask = torch.tensor(
                [[0] * (width - len(ids)) + [1] * len(ids) for _, _, ids in batch],
                device="cuda",
            )
            out = model.generate(
                input_ids=x,
                attention_mask=mask,
                max_new_tokens=cap,
                use_cache=True,
                do_sample=False,
                pad_token_id=0,
                eos_token_id=166101,
                logits_to_keep=1,
            )
            for (idx, text, _), seq in zip(batch, out[:, width:].tolist(), strict=True):
                ended = 166101 in seq
                if ended:
                    seq = seq[: seq.index(166101)]
                pred = (
                    tok.decode(seq, skip_special_tokens=False).strip() if ended else ""
                )
                row = {
                    "id": idx,
                    "output": pred or text,
                    "fallback": not pred,
                    "tokens": len(seq),
                    "sha256": digest,
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.add(idx)
            stream.flush()
            print(
                "rows",
                len(done),
                "width",
                width,
                "latency",
                round(time.monotonic() - start, 2),
                "peak",
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    assert len(done) == 374
    print("total seconds", round(time.monotonic() - wall, 2))


if __name__ == "__main__":
    main()
