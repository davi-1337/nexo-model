"""Shard the fixed grade_cuda.py batches across single-node torchrun workers.

Place train.py and this script in /workspace. Prepare the official BF16 base
with 'python train.py fetch --base /workspace/nanbeige'. All candidates need
compose/config.json and grading/heldout-374.jsonl. C1 uses compose/start.safetensors.
C3best needs c3/report.json and c3/64/adapters.safetensors. No training rows needed.
C4 uses the best step in c4/report.json and c4/<step>/adapters.safetensors.
Supply an independent --expected-sha256 for C4 during both checks and inference.

Run 'python grade_distributed.py --candidate c1 --check' first. Then use
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 grade_distributed.py --candidate c1
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --standalone --nproc_per_node=4 grade_distributed.py --candidate c3best

Each GPU runs a full model replica. Workers share a local POSIX filesystem.
No NCCL or model parallelism is required. The last worker to finish validates
all batches in the original order, then publishes one candidate-specific file
with an atomic rename. Restart the same command to reuse complete batches.
An existing final output must be complete and match the pinned adapter.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import torch
import train as t
from safetensors.torch import load_file

EVAL = "cc478d515b2bea448f1e57d7efd4bf08196002384d238dbad225865ddc627cc4"
CONFIG = "09df948c11b98a8f97c38998e103a26dbd0c0e930ad8e14fd20101dba3a03fc2"
TRAINER = "be007a4346dd662b753b8aeabf3163e905c1ccb26c193dda1f4564e537ed6337"
ADAPTERS = {
    "c1": "ba51944888d335d83a9ec63f49a0d2f6bf59cc23850e910cae6ab7ccf93a6d6e",
    "c2": "9ad89364adf439e8c997fce4c0bf5957a0e76b191dd54bb2d7670f1bb8084578",
    "c3": "41ede7e79e85d6734e07d7a3938c1b527ab3dd9e397b20d2ff6559a5566f4cee",
    "c3best": "c545aab9dae425ef29614f7b2ce32de48c08f0574d9a43e308787a14c638b57b",
}
STEPS = {"c2": 704, "c3": 967, "c3best": 64}
BATCH = 32
ROWS = 374


def require(ok, message):
    if not ok:
        raise ValueError(message)


def adapter_digest(name, expected_sha256=None):
    if name in ("c4", "c5"):
        require(
            re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256 or ""),
            "C4 or C5 requires --expected-sha256 with 64 hexadecimal digits",
        )
        return expected_sha256.lower()
    require(expected_sha256 is None, "--expected-sha256 is only valid for C4")
    return ADAPTERS[name]


def adapter(root, name, expected_sha256=None):
    digest = adapter_digest(name, expected_sha256)
    if name == "c1":
        path = root / "compose/start.safetensors"
    else:
        base = root / name[:2]
        report = json.loads((base / "report.json").read_text())
        require(
            report["complete"] and report["base"] == t.REV,
            "Incomplete or unrelated run",
        )
        selected = report["validation"][-1] if name == "c3" else report["best"]
        if name in ("c4", "c5"):
            require(
                report["complete"] is True
                and isinstance(selected, dict)
                and type(selected.get("step")) is int
                and selected["step"] >= 0
                and type(selected.get("loss")) in (int, float)
                and math.isfinite(selected["loss"])
                and selected["loss"] >= 0
                and selected.get("sha256") == digest,
                "Invalid field best checkpoint or SHA-256 mismatch",
            )
        else:
            require(
                (selected["step"], selected["sha256"]) == (STEPS[name], digest),
                "Checkpoint mismatch",
            )
        path = base / str(selected["step"]) / "adapters.safetensors"
    t.verify(path, digest)
    return load_file(str(path))


def attach(model, state, check_only=False):
    params = t.attach(model)
    require(
        params.keys() == state.keys()
        and len(params) == 16
        and sum(p.numel() for p in params.values()) == 425984,
        "Wrong adapter keys",
    )
    for k, v in params.items():
        a = state[k]
        require(
            a.dtype == torch.float32
            and a.shape == v.shape
            and torch.isfinite(a).all().item(),
            "Invalid adapter tensor",
        )
        if not check_only:
            v.copy_(a)
    model.eval()


def preflight(state):
    cfg_cls, lm_cls = t.classes()
    config = cfg_cls.from_pretrained(
        t.BASE, local_files_only=True, attn_implementation="sdpa"
    )
    with torch.device("meta"):
        model = lm_cls(config)
    expected = json.loads((t.BASE / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    require(
        config.num_loops == 2
        and set(model.state_dict()) == set(expected)
        and set(expected.values()) == set(t.SHARDS),
        "Base layout changed",
    )
    attach(model, state, check_only=True)


def prepare(root, name, check=False, expected_sha256=None):
    t.verify(Path(t.__file__), TRAINER)
    inputs = root / "grading/heldout-374.jsonl"
    config = root / "compose/config.json"
    t.verify(inputs, EVAL)
    t.verify(config, CONFIG)
    t.BASE = root / "nanbeige"
    state = adapter(root, name, expected_sha256)
    if check:
        for filename, expected in t.SHARDS.items():
            t.verify(t.BASE / filename, expected)
        preflight(state)
    else:
        for filename, expected in t.FILES.items():
            t.verify(t.BASE / filename, expected)
    tok = t.tokenizer()
    tok.padding_side = "left"
    prompt = json.loads(config.read_text())["prompt"]
    samples = []
    for line in inputs.read_text().splitlines():
        row = json.loads(line)
        dialog = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": row["input"]},
        ]
        ids = tok.apply_chat_template(
            dialog, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        require(ids.count(tok.eos_token_id) == 2, "Prompt boundary changed")
        samples.append((row["id"], row["input"], ids))
    require(
        len({s[0] for s in samples}) == len(samples) == ROWS, "Wrong evaluation size"
    )
    samples.sort(key=lambda x: len(x[2]))
    return state, tok, [samples[i : i + BATCH] for i in range(0, len(samples), BATCH)]


def shape(batch):
    width = len(batch[-1][2])
    return width, max(128, min(2048, width + 64))


def schedule(batches, world):
    # Long batches start first. Moving full batches keeps every original cap.
    plans = [[] for _ in range(world)]
    costs = [0] * world
    for i in reversed(range(len(batches))):
        rank = min(range(world), key=lambda r: costs[r])
        plans[rank].append(i)
        costs[rank] += shape(batches[i])[1]
    return plans


def infer(model, tok, batch, digest, device="cuda"):
    width, cap = shape(batch)
    x = torch.tensor(
        [[0] * (width - len(ids)) + ids for _, _, ids in batch], device=device
    )
    mask = torch.tensor(
        [[0] * (width - len(ids)) + [1] * len(ids) for _, _, ids in batch],
        device=device,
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
    results = []
    for (idx, text, _), seq in zip(batch, out[:, width:].tolist(), strict=True):
        ended = 166101 in seq
        if ended:
            seq = seq[: seq.index(166101)]
        pred = tok.decode(seq, skip_special_tokens=False).strip() if ended else ""
        results.append(
            {
                "id": idx,
                "output": pred or text,
                "fallback": not pred,
                "tokens": len(seq),
                "sha256": digest,
            }
        )
    return results


def validate(rows, batches, digest):
    expected = [(idx, text, shape(b)[1]) for b in batches for idx, text, _ in b]
    require(len(rows) == len(expected), "Incomplete predictions")
    for row, (idx, text, cap) in zip(rows, expected, strict=True):
        require(
            set(row) == {"id", "output", "fallback", "tokens", "sha256"}
            and row["id"] == idx
            and row["sha256"] == digest,
            "Wrong prediction identity or order",
        )
        require(
            type(row["tokens"]) is int
            and 0 <= row["tokens"] <= cap
            and type(row["fallback"]) is bool,
            "Wrong decoding metadata",
        )
        require(
            type(row["output"]) is str
            and (
                row["output"] == text
                if row["fallback"]
                else bool(row["output"].strip())
            ),
            "Invalid fallback",
        )
    return rows


def read(path, batches, digest):
    # File iteration keeps Unicode line separators inside JSON strings.
    with path.open(encoding="utf-8") as stream:
        return validate([json.loads(line) for line in stream], batches, digest)


def atomic(path, rows):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
        out.flush()
        os.fsync(out.fileno())
    Path(out.name).replace(path)


def execute(work, name, batches, rank, world, generate, expected_sha256=None):
    digest = adapter_digest(name, expected_sha256)
    fingerprint = hashlib.sha256(
        (t.sha(Path(__file__)) + digest + EVAL + CONFIG + TRAINER).encode()
    ).hexdigest()[:20]
    folder = work / (".batches-" + name + "-" + fingerprint)
    folder.mkdir(mode=0o700, exist_ok=True)
    final = work / (name + "-predictions.jsonl")
    parts = [folder / f"{i:02d}.jsonl" for i in range(len(batches))]
    start = time.monotonic()
    if final.exists():
        read(final, batches, digest)
        print(name, "complete output already exists", t.sha(final), flush=True)
        return
    for i in schedule(batches, world)[rank]:
        part = parts[i]
        batch = batches[i]
        if part.exists():
            read(part, [batch], digest)
            continue
        rows = validate(generate(batch), [batch], digest)
        atomic(part, rows)
        print(
            name,
            "rank",
            rank,
            "batch",
            i,
            "rows",
            len(rows),
            "width/cap",
            shape(batch),
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    # Workers can exit immediately. The last finisher sees all atomic shards.
    with (folder / "merge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            read(final, batches, digest)
        elif all(p.is_file() for p in parts):
            rows = [
                r
                for path, b in zip(parts, batches, strict=True)
                for r in read(path, [b], digest)
            ]
            require(
                len(rows) == len({r["id"] for r in rows}) == ROWS,
                "Duplicate or missing predictions",
            )
            atomic(final, rows)
            read(final, batches, digest)
            print(
                name,
                "merged",
                len(rows),
                "fallbacks",
                sum(r["fallback"] for r in rows),
                "sha256",
                t.sha(final),
                flush=True,
            )


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=Path("/workspace"))
    cli.add_argument("--candidate", choices=[*ADAPTERS, "c4", "c5"], required=True)
    cli.add_argument(
        "--expected-sha256",
        help="Independent adapter SHA-256, required for C4 or C5 only",
    )
    cli.add_argument(
        "--check",
        action="store_true",
        help="Verify files, meta model, tokenizer and adapter on CPU",
    )
    cli.add_argument("--local-rank", "--local_rank", type=int)
    args = cli.parse_args()
    try:
        digest = adapter_digest(args.candidate, args.expected_sha256)
    except ValueError as exc:
        cli.error(str(exc))
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
    require(
        0 <= rank < world
        and int(os.getenv("RANK", "0")) == rank
        and int(os.getenv("WORLD_SIZE", "1")) == world,
        "Use single-node torchrun",
    )
    require(args.local_rank in (None, rank), "Conflicting local rank")
    torch.set_num_threads(1)
    state, tok, batches = prepare(
        args.directory, args.candidate, args.check, args.expected_sha256
    )
    if args.check:
        print(
            "CPU verified",
            args.candidate,
            digest,
            "rows/width/cap",
            [(len(b), *shape(b)) for b in batches],
            "four-worker plan",
            schedule(batches, 4),
        )
        return
    require(
        torch.cuda.is_available() and torch.cuda.device_count() >= world,
        "Missing CUDA devices",
    )
    torch.cuda.set_device(rank)
    require(torch.cuda.is_bf16_supported(), "BF16 required")
    model = None

    def generate(batch):
        nonlocal model
        if model is None:
            model = t.load_base()
            attach(model, state)
        return infer(model, tok, batch, digest)

    execute(
        args.directory / "grading",
        args.candidate,
        batches,
        rank,
        world,
        generate,
        args.expected_sha256,
    )


if __name__ == "__main__":
    main()
