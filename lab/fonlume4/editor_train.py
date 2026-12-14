"""Fit a three-way router and edit-aware Nanbeige adapters with one shared prefill."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

import editor_core as spec
import recurrence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "linux/nanbeige"))
import train as t

dist = torch.distributed
SEED = 4199
GATE = 0.18
GAIN = 6.0
RATE = 0.00015
DENSE_RATE = 0.000022
HEAD_RATE = 0.0014
EPOCHS = 3


def encode(tok, row):
    source, target = row["input"], row["target"]
    head = spec.prompt(source)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    pre = enc(head)
    full = enc(head + target + tok.eos_token)
    plain = enc(head + source)
    n = len(pre)
    if (
        not 0 < n < len(full) <= 4096
        or full[:n] != pre
        or plain[:n] != pre
        or full[-1] != 166101
        or pre.count(166101) != 2
        or set(full[n:-1]).intersection(tok.all_special_ids)
        or tok.decode(full[n:-1]) != target
    ):
        raise ValueError("Unrepresentable example " + str(row["id"]))
    marks = spec.boundaries(plain[n:], full[n:-1])
    return [full, n, spec.label(source, target), marks]


def prepare(data, dest):
    t.classes()
    tok = t.tokenizer()
    settings = {
        "revision": t.REV,
        "prompt": spec.PROMPT,
        "format": ["tokens", "prefix_length", "decision", "changed_positions"],
        "splits": {},
    }
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    for part in ("train", "dev"):
        path = data / (part + ".jsonl")
        rows = spec.jsonlines(path)
        source = {r["input"] for r in rows}
        if not rows or seen.intersection(source):
            raise ValueError("Empty or overlapping fold")
        seen.update(source)
        payload = [encode(tok, row) for row in rows]
        out = dest / (part + ".jsonl")
        with out.open("w") as fp:
            for item in payload:
                print(json.dumps(item, separators=(",", ":")), file=fp)
        settings["splits"][part] = {
            "sha256": t.sha(out),
            "source_sha256": t.sha(path),
            "rows": len(rows),
            "labels": dict(Counter(spec.LABELS[r[2]] for r in payload)),
            "max_tokens": max(len(r[0]) for r in payload),
            "targets": sum(len(r[0]) - r[1] for r in payload),
            "weighted_positions": sum(len(r[3]) for r in payload),
        }
    t.write(dest / "manifest.json", settings)
    print(json.dumps(settings["splits"]), flush=True)


class Dense(nn.Module):
    """Every entry of the full weight offset is independent. No factorization."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.delta = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.float32))

    def forward(self, x):
        return self.base(x) + F.linear(x, self.delta.to(x.dtype))


def attach(model, layers=spec.LAYERS, keys=spec.KEYS, dense=False):
    adapt = Dense if dense else t.Adapter
    model.requires_grad_(False)
    for layer in model.model.layers[-layers:]:
        for name in keys:
            attr = name.split(".")[-1]
            setattr(layer.self_attn, attr, adapt(getattr(layer.self_attn, attr)))
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    marker = ".delta" if dense else ".lora_"
    if len(params) != len(keys) * layers * (1 if dense else 2) or any(
        marker not in k for k in params
    ):
        raise ValueError("Wrong adapter layout")
    return params


def detach(module, args, kwargs):
    # Both recurrences affect prediction. Restrict backpropagation to the final
    # physical suffix, avoiding an activation tape through the entire first pass.
    if args:
        return (args[0].detach(), *args[1:]), kwargs
    kwargs["hidden_states"] = kwargs["hidden_states"].detach()
    return args, kwargs


def batches(rows, world, seed=None):
    """Pad only the shortest bucket. Padding replicas have zero loss."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    grid = []
    while order:
        width = len(rows[order[-1]][0])
        size = world * (
            1 if width > 900 else 2 if width > 450 else 4 if width > 230 else 6
        )
        ids = order[-size:]
        del order[-size:]
        grid.append(ids + [-1] * (-len(ids) % world))
    if seed is not None:
        random.Random(seed).shuffle(grid)
    return grid


def terms(model, head, items, live, device, gain=GAIN):
    ids, rows, cols, y = t.batch([(r[0], r[1]) for r in items], device)
    hidden = model.model(
        input_ids=ids, use_cache=False, return_dict=True
    ).last_hidden_state
    # Only the very last state of the prompt can condition the routing decision.
    ends = torch.tensor([r[1] - 1 for r in items], device=device)
    x = hidden[torch.arange(len(items), device=device), ends].float()
    classes = torch.tensor([r[2] for r in items], device=device)
    z = head(F.layer_norm(x, (x.shape[-1],), eps=1e-5))
    router = F.cross_entropy(z, classes, reduction="none")
    correct = (z.argmax(1) == classes).float()
    weights = []
    for seq, n, kind, marked in items:
        w = [1.0] * (len(seq) - n)
        for j in marked:
            w[j] = gain
        denom = sum(w)
        weights.extend(v / denom for v in w)
    logit = model.lm_head(hidden[rows, cols])
    nll = F.cross_entropy(logit.float(), y, reduction="none")
    weight = torch.tensor(weights, device=device)
    token = torch.zeros_like(router).scatter_add_(0, rows, nll * weight)
    mask = torch.tensor(live, dtype=torch.float32, device=device)
    # A correct source is a useful negative for the router. It should not
    # dominate the gradient for rare rewrites in long messages.
    scaled = token * torch.where(classes == 0, 0.30, 1.0)
    objective = ((scaled + GATE * router) * mask).sum()
    stats = torch.stack(
        [
            objective.detach(),
            (token.detach() * mask).sum(),
            (router.detach() * mask).sum(),
            (correct * mask).sum(),
            mask.sum(),
            (mask[rows]).sum(),
        ]
    )
    return objective, stats


def subset(rows, ids, rank, world):
    part = ids[rank::world]
    return [rows[max(0, i)] for i in part], [int(i >= 0) for i in part]


@torch.no_grad()
def validate(model, head, dev, rank, world):
    model.eval()
    sums = torch.zeros(6, device="cuda", dtype=torch.float64)
    for ids in batches(dev, world):
        entries, live = subset(dev, ids, rank, world)
        _, values = terms(model, head, entries, live, "cuda")
        sums += values
    sums = sums.cpu()
    if world > 1:
        dist.all_reduce(sums)
    if int(sums[4]) != len(dev) or not torch.isfinite(sums).all():
        raise ValueError("Incomplete validation")
    return {
        name: float(value / len(dev))
        for name, value in zip(
            ["objective", "token", "router", "accuracy"], sums[:4], strict=True
        )
    }


def sync(params, count, world, group):
    if world > 1:
        packed = torch.cat([p.grad.flatten() for p in params.values()])
        if group is None:
            packed = packed.cpu()
        dist.all_reduce(packed, group=group)
        packed = (packed / count).cuda()
        for p, g in zip(
            params.values(),
            packed.split([p.numel() for p in params.values()]),
            strict=True,
        ):
            p.grad.copy_(g.view_as(p))
    else:
        for p in params.values():
            p.grad.div_(count)
    return nn.utils.clip_grad_norm_(
        params.values(), 1.0, error_if_nonfinite=True
    ).item()


def export(dest, params, head, dense, config=None):
    t.MLX = config or (spec.DENSE_CONFIG if dense else spec.CONFIG)
    if dense:
        params = {k: p.detach().to(torch.bfloat16) for k, p in params.items()}
    digest = t.export(dest, params)
    save_file(
        {k: v.detach().float().cpu().contiguous() for k, v in head.named_parameters()},
        dest / "router.safetensors",
    )
    for name, state in [
        ("adapters.safetensors", params),
        ("router.safetensors", dict(head.named_parameters())),
    ]:
        replay = load_file(str(dest / name))
        if set(replay) != set(state) or not all(
            torch.equal(v.detach().cpu(), replay[k]) for k, v in state.items()
        ):
            raise ValueError("Export changed weights")
    return {
        "adapters.safetensors": digest,
        "adapter_config.json": t.sha(dest / "adapter_config.json"),
        "router.safetensors": t.sha(dest / "router.safetensors"),
    }


def train(args):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if rank != int(os.environ.get("RANK", "0")):
        raise ValueError("One host only")
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if world > 1:
        dist.init_process_group("gloo")
    nccl_group = (
        dist.new_group(backend="nccl") if world > 1 and not args.host_sync else None
    )
    dense = args.method != "lora"
    recurrent = args.method in recurrence.MODES
    config = (
        recurrence.config(args.method)
        if recurrent
        else (spec.DENSE_CONFIG if dense else spec.CONFIG)
    )
    rate = args.lr or (DENSE_RATE if dense else RATE)
    t.BASE = args.base
    meta = json.loads((args.data / "manifest.json").read_text())
    assert meta["revision"] == t.REV and meta["prompt"] == spec.PROMPT
    for part in meta["splits"]:
        t.verify(args.data / (part + ".jsonl"), meta["splits"][part]["sha256"])
    rows, dev = [spec.jsonlines(args.data / (p + ".jsonl")) for p in ("train", "dev")]
    order = []
    epoch_ends = []
    for epoch in range(args.epochs):
        order.extend(batches(rows, world, args.seed + epoch))
        epoch_ends.append(len(order))
    start = time.monotonic()
    model = t.load_base()
    if recurrent:
        params = recurrence.attach(model, args.method)
        torch.manual_seed(args.seed + 1 + rank)
    else:
        model.model.layers[-spec.LAYERS].register_forward_pre_hook(
            detach, with_kwargs=True
        )
        params = attach(model, dense=dense)
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
    head = nn.Linear(model.config.hidden_size, 3, device="cuda", dtype=torch.float32)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    trainable = {**params, **{"router." + k: v for k, v in head.named_parameters()}}
    opt = torch.optim.AdamW(
        [
            {"params": list(params.values()), "lr": rate},
            {"params": list(head.parameters()), "lr": HEAD_RATE},
        ],
        weight_decay=0.01,
        fused=True,
    )
    out = args.out
    ident = {
        "trainable": sum(p.numel() for p in trainable.values()),
        "adapter": config,
        "recurrence": t.sha(Path(recurrence.__file__)) if recurrent else None,
        "method": args.method,
        "router": sum(p.numel() for p in head.parameters()),
        "seed": args.seed,
        "base": t.REV,
        "data": meta,
        "epochs": args.epochs,
        "gpus": world,
        "gpu": torch.cuda.get_device_name(),
        "steps": len(order),
        "lr": rate,
        "router_lr": HEAD_RATE,
        "gate_weight": GATE,
        "gain": args.gain,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "script": t.sha(Path(__file__)),
        "core": t.sha(Path(spec.__file__)),
        "support": t.sha(Path(t.__file__)),
    }
    old = 0
    if args.resume:
        saved = torch.load(out / "optimizer.pt", map_location="cpu", weights_only=True)
        report = saved["report"]
        if report["identity"] != ident:
            raise ValueError("Resume identity mismatch")
        old = report["history"][-1]["step"]
        with torch.no_grad():
            for k, p in trainable.items():
                p.copy_(saved["weights"][k])
        opt.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
    else:
        if rank == 0:
            out.mkdir(exist_ok=False, parents=True)
        report = {
            "identity": ident,
            "history": [],
            "trace": [],
            "initial": validate(model, head, dev, rank, world),
        }
    if rank == 0:
        print(
            "Editor",
            ident["trainable"],
            "updates",
            len(order),
            report["initial"],
            flush=True,
        )
    goals = set(epoch_ends + [len(order) // (args.epochs * 2)])
    if world > 1:
        dist.barrier()
    clock = time.monotonic()
    prior = report.get("train_eval_seconds", 0.0)
    warm = max(1, int(0.055 * len(order)))
    for step, ids in enumerate(order, 1):
        if step <= old:
            continue
        model.train()
        factor = min(1.0, step / warm) * (
            0.2
            + 0.8
            * (1 + math.cos(math.pi * max(0, step - warm) / max(1, len(order) - warm)))
            / 2
        )
        for group, lr in zip(opt.param_groups, [rate, HEAD_RATE], strict=True):
            group["lr"] = lr * factor
        opt.zero_grad(set_to_none=True)
        batch, live = subset(rows, ids, rank, world)
        objective, stats = terms(model, head, batch, live, "cuda", args.gain)
        objective.backward()
        count = sum(i >= 0 for i in ids)
        norm = sync(trainable, count, world, nccl_group)
        opt.step()
        stats = stats.cpu().double()
        if world > 1:
            dist.all_reduce(stats)
        if int(stats[4]) != count or not torch.isfinite(stats).all() or norm <= 0:
            raise ValueError("Invalid update")
        if rank == 0:
            item = {
                "step": step,
                "seen": count,
                "targets": int(stats[5]),
                "loss": float(stats[0] / count),
                "token": float(stats[1] / count),
                "router": float(stats[2] / count),
                "accuracy": float(stats[3] / count),
                "grad": norm,
                "lr": factor * rate,
            }
            report["trace"].append(item)
            if step <= 2 or step % 30 == 0:
                print(
                    step,
                    round(item["loss"], 5),
                    round(norm, 3),
                    round(time.monotonic() - clock, 1),
                    flush=True,
                )
        if step not in goals:
            continue
        dev_score = validate(model, head, dev, rank, world)
        if any(p._version != v or p.grad is not None for p, v in frozen):
            raise ValueError("Base changed")
        flat = (
            torch.cat([p.detach().flatten() for p in trainable.values()]).cpu().numpy()
        )
        digests = [hashlib.sha256(flat.tobytes()).hexdigest()] * world
        peak = torch.tensor(torch.cuda.max_memory_allocated())
        if world > 1:
            dist.all_gather_object(digests, digests[rank])
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if len(set(digests)) != 1:
            raise ValueError("Replica mismatch")
        if rank == 0:
            files = export(out / str(step), params, head, dense, config)
            report["history"].append(
                {"step": step, "files": files, "replica": digests[0], **dev_score}
            )
            report.update(
                best=min(report["history"], key=lambda x: x["objective"]),
                peak=int(peak),
                complete=step == len(order),
                train_eval_seconds=prior + time.monotonic() - clock,
                seconds=time.monotonic() - start,
            )
            t.write(out / "report.json", report)
            torch.save(
                {
                    "report": report,
                    "weights": {k: p.detach().cpu() for k, p in trainable.items()},
                    "optimizer": opt.state_dict(),
                    "rng": torch.cuda.get_rng_state(),
                },
                out / "optimizer.tmp",
            )
            (out / "optimizer.tmp").replace(out / "optimizer.pt")
            print("Dev", step, dev_score, "best", report["best"]["step"], flush=True)
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=Path("/workspace/nanbeige"))
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--method", choices=["dense", "lora", *recurrence.MODES], default="dense"
    )
    cli.add_argument("--host-sync", action="store_true")
    cli.add_argument("--lr", type=float)
    cli.add_argument("--gain", type=float, default=GAIN)
    cli.add_argument("--epochs", type=int, default=EPOCHS)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    if args.prepare:
        prepare(args.data, args.out)
    else:
        train(args)
