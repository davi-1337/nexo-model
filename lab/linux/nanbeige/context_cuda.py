"""C4. Continue Refine with long messages and mixed clean and edited paragraphs."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
import train as t
from safetensors.torch import load_file

dist = torch.distributed
ROOT = Path("/workspace")
CONFIG = "863fecfd8115e4c2cc283f3e8a94c3c295c731890723f42be08a4b0e920edb60"
START = "9ad89364adf439e8c997fce4c0bf5957a0e76b191dd54bb2d7670f1bb8084578"
FIELD_CONFIG = "d813d28801e485f531b4363ed7ac7e007d18c12087ce1ca405ad31c2a570e4e9"
FIELD_START = "930a1ffab117f2ed8d7e26109c1c6e2c440a5211dab87201363653996de39b0c"
SEED = 7444
LR = 0.000035


def read(tok, settings, part):
    file = ROOT / "context" / (part + ".jsonl")
    count, sha = settings["splits"][part]
    t.verify(file, sha)
    pairs = []
    for line in file.read_text().splitlines():
        row = json.loads(line)
        chat = [
            {"role": "system", "content": settings["prompt"]},
            {"role": "user", "content": row["input"]},
        ]
        head = tok.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        target = row["target"]
        prompt = tok.encode(head, add_special_tokens=False)
        seq = tok.encode(head + target + tok.eos_token, add_special_tokens=False)
        if not (
            len(prompt) < len(seq) <= 4096
            and seq[: len(prompt)] == prompt
            and tok.decode(seq[len(prompt) : -1]) == target
            and seq[-1] == tok.eos_token_id
            and not set(seq[len(prompt) : -1]).intersection(tok.all_special_ids)
        ):
            raise ValueError("Invalid pair " + part + row["id"])
        pairs.append((seq, len(prompt)))
    if len(pairs) != count:
        raise ValueError("Incomplete fold")
    return pairs


def groups(rows, n):
    # Complete the shortest bucket deterministically, before any shuffling.
    rows = sorted(rows, key=lambda row: len(row[0]))
    rows = rows[: (-len(rows)) % n] + rows
    end = len(rows)
    buckets = []
    while end:
        length = len(rows[end - 1][0])
        size = n * (1 if length > 760 else 2 if length > 360 else 4)
        start = max(0, end - size)
        buckets.append(rows[start:end])
        end = start
    return buckets


@torch.no_grad()
def evaluate(m, dev, rank):
    m.eval()
    totals = torch.zeros(2, dtype=torch.float64)
    for b in dev:
        value, n = t.objective(m, b[rank::8], "cuda")
        totals[0] += value.item() * n
        totals[1] += n
    dist.all_reduce(totals)
    result = float(totals[0] / totals[1])
    if not 0 < result < 100:
        raise ValueError("Invalid validation loss")
    return result


def sync(weights, tokens):
    packed = torch.cat([p.grad.detach().flatten() for p in weights.values()]).cpu()
    packed *= tokens
    dist.all_reduce(packed)
    count = torch.tensor(tokens)
    dist.all_reduce(count)
    packed = (packed / count).cuda()
    for p, g in zip(
        weights.values(),
        packed.split([p.numel() for p in weights.values()]),
        strict=True,
    ):
        p.grad.copy_(g.view_as(p))
    return int(count)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", action="store_true")
    field = parser.parse_args().field
    study = "C5" if field else "C4"
    config = FIELD_CONFIG if field else CONFIG
    checkpoint = FIELD_START if field else START
    seed = 7455 if field else SEED
    rate = 2.5e-5 if field else LR
    t.BASE = ROOT / "nanbeige"
    t.verify(ROOT / "context/config.json", config)
    t.verify(ROOT / "context/adapters.safetensors", checkpoint)
    settings = json.loads((ROOT / "context/config.json").read_text())
    start = time.monotonic()
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["LOCAL_RANK"])
    assert world == 8 and rank == int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    dist.init_process_group("gloo")
    t.classes()
    tok = t.tokenizer()
    train = read(tok, settings, "train")
    valid = read(tok, settings, "dev")
    dev = groups(valid, world)
    assert sum(map(len, dev)) == len(valid)
    order = []
    rng = random.Random(seed)
    for _ in range(2):
        epoch = groups(train, world)
        rng.shuffle(epoch)
        order += epoch
    out = ROOT / study.lower()
    if rank == 0:
        out.mkdir(exist_ok=False)
        print(
            "train",
            len(train),
            "dev",
            len(valid),
            "steps",
            len(order),
            "max length",
            max(len(r[0]) for r in train),
            flush=True,
        )
    m = t.load_base()
    params = t.attach(m)
    state = load_file(str(ROOT / "context/adapters.safetensors"))
    assert params.keys() == state.keys()
    with torch.no_grad():
        for k, p in params.items():
            assert state[k].shape == p.shape and state[k].isfinite().all()
            p.copy_(state[k])
    versions = [(w, w._version) for w in m.parameters() if not w.requires_grad]

    # Detach at the entry to the adapted suffix on each recurrence. Both
    # recurrent passes contribute to the forward prediction. This reduces memory.
    def detach(mod, args, kwargs):
        if args:
            return (args[0].detach(), *args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"].detach()
        return args, kwargs

    m.model.layers[-4].register_forward_pre_hook(detach, with_kwargs=True)
    opt = torch.optim.AdamW(params.values(), lr=rate, weight_decay=0.01, fused=True)
    report = {
        "study": study,
        "seed": seed,
        "base": t.REV,
        "start": checkpoint,
        "script": t.sha(Path(__file__)),
        "trainer": t.sha(Path(t.__file__)),
        "config": config,
        "args": settings,
        "gpus": world,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "lr": rate,
        "params": sum(p.numel() for p in params.values()),
        "steps": len(order),
        "max_length": max(len(r[0]) for r in train),
        "epochs": 2,
        "history": [],
        "initial": evaluate(m, dev, rank),
    }
    if rank == 0:
        print("initial", report["initial"], flush=True)
    seen = tokens = 0
    for step, b in enumerate(order, 1):
        m.train()
        opt.zero_grad(set_to_none=True)
        loss, n = t.objective(m, b[rank::world], "cuda")
        loss.backward()
        tokens += sync(params, n)
        norm = torch.nn.utils.clip_grad_norm_(
            params.values(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        seen += len(b)
        if rank == 0 and (step <= 2 or step % 20 == 0):
            print(
                "update",
                step,
                "examples",
                seen,
                "rank0",
                round(loss.item(), 6),
                "norm",
                round(norm.item(), 6),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if step not in (16, 48, 96, len(order) // 2, len(order) * 3 // 4, len(order)):
            continue
        value = evaluate(m, dev, rank)
        flat = torch.cat([p.detach().flatten() for p in params.values()]).cpu().numpy()
        digests = [None] * world
        dist.all_gather_object(digests, hashlib.sha256(flat.tobytes()).hexdigest())
        if len(set(digests)) != 1 or any(
            w._version != v or w.grad is not None for w, v in versions
        ):
            raise RuntimeError("Replica or frozen weight mismatch")
        peak = torch.tensor(torch.cuda.max_memory_allocated())
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank == 0:
            dest = out / str(step)
            digest = t.export(dest, params)
            restored = load_file(str(dest / "adapters.safetensors"))
            assert all(
                torch.equal(restored[k], p.detach().cpu()) for k, p in params.items()
            )
            item = {
                "step": step,
                "seen": seen,
                "loss": value,
                "sha256": digest,
                "replicas": digests[0],
            }
            report["history"].append(item)
            report["best"] = min(report["history"], key=lambda r: r["loss"])
            report.update(
                complete=step == len(order),
                seconds=time.monotonic() - start,
                peak=int(peak),
                tokens=tokens,
                seen=seen,
            )
            t.write(out / "report.json", report)
            print("validation", step, value, "best", report["best"]["step"], flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
