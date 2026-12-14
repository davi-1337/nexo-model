"""Full cross-attention updates for a frozen Cohere Transcribe 2 recognizer."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import acoustic

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "linux/cohere"))
import fleurs_s7 as sound
import train_s7 as a

s, t, f, dist = a.s, a.t, a.f, a.dist
SEED = 4013
RATE = 0.000015
VIEWS = ("clean", "white_10", "smooth_16", "white_22")
LANG = {"pt": "pt_br", "en": "en_us"}


class Projection(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.enabled = True
        self.delta = nn.Parameter(torch.zeros_like(linear.weight, dtype=torch.float32))

    def forward(self, x):
        value = self.linear(x)
        if self.enabled:
            value = value + F.linear(x, self.delta.to(x.dtype))
        return value


def attach(model):
    model.requires_grad_(False)
    model.eval()
    switches = []
    for layer in model.model.decoder.layers:
        for name in ("q_proj", "v_proj"):
            block = Projection(getattr(layer.encoder_attn, name))
            setattr(layer.encoder_attn, name, block)
            switches.append(block)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if len(switches) != len(params) or any(not k.endswith(".delta") for k in params):
        raise ValueError("Invalid dense speech adapter")
    return switches, params


def load_model(base, verify=True):
    if verify:
        for key, expected in a.s6.BASE.items():
            f.checked(base / key, expected)
    tok = t.Tokenizer.from_file(str(base / "tokenizer.json"))
    processor = json.loads((base / "processor_config.json").read_text())
    fe = t.CohereAsrFeatureExtractor(**processor["feature_extractor"])
    fe.dither = 0.0
    model, info = t.CohereAsrV2ForConditionalGeneration.from_pretrained(
        str(base),
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError("Checkpoint mismatch", info)
    model.to("cuda").eval()
    return model, fe, tok


def verify(data):
    rows = {}
    ids, digests = set(), set()
    cursor = 0
    for name in ("train", "dev"):
        rows[name] = [
            json.loads(r) for r in (data / (name + ".jsonl")).read_text().splitlines()
        ]
        for row in rows[name]:
            if (
                row["split"] != name
                or not row["normalized"]
                or row["id"] in ids
                or row["sha256"] in digests
                or cursor != row["offset"]
                or row["source"] not in ("fleurs", "ami", "mls")
                or not 32000 <= row["samples"] <= 400000
            ):
                raise ValueError("Corrupt or overlapping manifest")
            ids.add(row["id"])
            digests.add(row["sha256"])
            cursor += row["samples"]
    pcm = t.np.memmap(data / "audio.pcm", dtype="<i2", mode="r")
    if len(pcm) != cursor:
        raise ValueError("Wrong audio length")
    return rows["train"], rows["dev"], pcm


def targets(logp, teacher, y, written, eos):
    """Trust written supervision, soften noisy labels by clean-teacher agreement.

    For lowercased transcripts exclude first tokens, endings and teacher
    disagreements. Scale the remaining per-token supervision by the reference
    probability instead of applying a hard pseudo-label at every agreement.
    """
    valid = y.ne(-100)
    reference = y.masked_fill(~valid, 0)
    probability = teacher.gather(-1, reference[..., None]).squeeze(-1)
    agreed = valid & teacher.argmax(-1).eq(y) & y.ne(eos)
    agreed &= valid.long().cumsum(1) > 1
    w = torch.where(written[:, None], 0.40 * valid, 0.16 * probability * agreed)
    nll = F.nll_loss(logp.transpose(1, 2), y, ignore_index=-100, reduction="none")
    kl = F.kl_div(logp, teacher, reduction="none").sum(-1)
    per_token = (1 - w) * kl + w * nll
    obj = s.average(per_token, valid)
    values = torch.stack(
        [
            obj.detach(),
            s.average(kl.detach(), valid),
            s.average(nll.detach(), valid),
            valid.sum(),
            w.sum(),
        ]
    )
    return obj, values


def update(runner, params, opt, views, group, world, nccl, clean_only):
    model, switches, _fe, _tok = runner
    clean, mixed, y = views
    opt.zero_grad(set_to_none=True)
    bridge = switches[-1] if isinstance(switches[-1], acoustic.Bridge) else None
    if bridge is not None:
        bridge.start()
    teacher = s.anchor(model, switches, clean)
    logp = model(**(clean if clean_only else mixed)).logits.float().log_softmax(-1)
    written = torch.tensor([r["source"] == "fleurs" for r in group], device=y.device)
    loss, stats = targets(logp, teacher, y, written, model.config.eos_token_id)
    if bridge is not None:
        extra = bridge.discrepancy(
            clean["attention_mask"], model.config.encoder_config.subsampling_factor
        )
        loss = loss + acoustic.MATCH * extra
        stats[0] = loss.detach()
    loss.backward()
    if world > 1:
        if nccl is None:
            a.synchronize(params, world)
        else:
            flat = torch.cat([p.grad.flatten() for p in params.values()])
            dist.all_reduce(flat, group=nccl)
            flat.div_(world)
            for p, grad in zip(
                params.values(),
                flat.split([p.numel() for p in params.values()]),
                strict=True,
            ):
                p.grad.copy_(grad.view_as(p))
    norm = nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    opt.step()
    stats = torch.cat([stats, norm[None]]).double().cpu()
    if world > 1:
        dist.all_reduce(stats)
        stats[:3] /= world
        stats[-1] /= world
    if not torch.isfinite(stats).all() or stats[-1] <= 0:
        raise ValueError("Invalid speech update")
    return dict(
        zip(
            ("loss", "kl", "nll", "tokens", "ce_mass", "grad"),
            stats.tolist(),
            strict=True,
        )
    )


@torch.inference_mode()
def development(runner, dev, pcm, rank, world):
    """Use identical decodes on the same development items at every snapshot."""
    stats = torch.zeros((2, 2, 5), dtype=torch.int64)
    for j, lang in enumerate(LANG):
        part = sorted(
            [r for r in dev if r["language"] == lang],
            key=lambda r: (r["samples"], r["id"]),
        )
        for i, snr in enumerate((None, 12)):
            for start in range(rank * 8, len(part), world * 8):
                batch = part[start : start + 8]
                waves = [
                    sound.noise(x.numpy().astype("float32") / 32768, row["id"], snr)
                    for x, row in zip(a.samples(batch, pcm), batch, strict=True)
                ]
                results = f.pair(*runner, lang, waves)
                for ((base, _, _), (candidate, _, capped)), row in zip(
                    results, batch, strict=True
                ):
                    ref = row["normalized"]
                    orig, curr = f.score(ref, base), f.score(ref, candidate)
                    stats[i, j] += torch.tensor(
                        [orig["edits"], curr["edits"], orig["words"], 1, capped]
                    )
    if world > 1:
        dist.all_reduce(stats)
    if int(stats[:, :, 3].sum()) != 2 * len(dev) or (stats[:, :, 2] == 0).any():
        raise ValueError("Incomplete development decoding")
    summary = {}
    totals = []
    for i, condition in enumerate(("clean", "noise")):
        for j, lang in enumerate(LANG):
            old, new, words, n, caps = stats[i, j].tolist()
            summary[lang + "_" + condition] = {
                "base": old,
                "adapted": new,
                "words": words,
                "rows": n,
                "capped": caps,
            }
            totals.append(new / words)
    return {"objective": sum(totals) / len(totals), "counts": summary}


def save(folder, params):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "adapter.safetensors"
    state = {n: p.detach().bfloat16().cpu().contiguous() for n, p in params.items()}
    t.save_file(state, str(path))
    replay = t.load_file(str(path))
    if set(state) != set(replay) or not all(
        torch.equal(v, replay[k]) for k, v in state.items()
    ):
        raise ValueError("Bad export")
    return t.sha(path)


def run(args):
    start = time.monotonic()
    rank, world = int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if rank != int(os.getenv("RANK", "0")):
        raise ValueError("One node only")
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if world > 1:
        dist.init_process_group("gloo")
    nccl = dist.new_group(backend="nccl") if world > 1 and not args.host_sync else None
    train, dev, pcm = verify(args.data)
    if rank == 0:
        args.out.mkdir(exist_ok=False, parents=True)
        for name, expected in a.s6.BASE.items():
            f.checked(args.base / name, expected)
    if world > 1:
        dist.barrier()
    model, fe, tok = load_model(args.base, False)
    frozen = [(p, p._version) for p in model.parameters()]
    switches, params = attach(model)
    if len(params) != 16 or any(
        tuple(p.shape) != (1024, 1024) for p in params.values()
    ):
        raise ValueError("Unexpected projection layout")
    groups = [{"params": list(params.values()), "lr": args.lr}]
    if args.bridge:
        added = acoustic.augment(model, switches)
        params.update(added)
        groups.append({"params": list(added.values()), "lr": acoustic.RATE})
    runner = model, switches, fe, tok
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01, fused=True)
    torch.manual_seed(SEED + rank + 1)
    blocks = a.layout(train, args.batch, world)
    order = []
    for epoch in range(args.epochs):
        shuffled = list(blocks)
        random.Random(SEED + epoch).shuffle(shuffled)
        order.extend(shuffled)
    goals = {max(1, len(blocks) // 2), *range(len(blocks), len(order) + 1, len(blocks))}
    ident = {
        "bridge": {
            "width": acoustic.WIDTH,
            "rate": acoustic.RATE,
            "bound": acoustic.BOUND,
            "weight": acoustic.MATCH,
            "code": t.sha(Path(acoustic.__file__)),
        }
        if args.bridge
        else None,
        "trainable": sum(p.numel() for p in params.values()),
        "base": a.s6.BASE,
        "base_name": "CohereLabs/cohere-transcribe-2.0",
        "gpu": torch.cuda.get_device_name(),
        "gpus": world,
        "lr": args.lr,
        "seed": SEED,
        "batch": args.batch,
        "epochs": args.epochs,
        "steps": len(order),
        "views": [VIEWS[0]] if args.clean_only else list(VIEWS),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "transformers": t.transformers.__version__,
        "data": {p: t.sha(args.data / p) for p in ("train.jsonl", "dev.jsonl")},
        "train_rows": len(train),
        "dev_rows": len(dev),
        "train_samples": sum(r["samples"] for r in train),
        "scripts": {
            Path(p).name: t.sha(Path(p))
            for p in [
                __file__,
                a.__file__,
                s.__file__,
                t.__file__,
                f.__file__,
                sound.__file__,
                a.s6.__file__,
            ]
        },
    }
    report = {"identity": ident, "history": [], "trace": []}
    if rank == 0:
        print(
            "Voice",
            ident["trainable"],
            "steps",
            len(order),
            "views",
            ident["views"],
            flush=True,
        )
    if world > 1:
        dist.barrier()
    clock = time.monotonic()
    warm = max(1, len(order) // 13)
    seen = 0
    for step, block in enumerate(order, 1):
        factor = min(1.0, step / warm) * (
            0.55
            + 0.45 * math.cos(math.pi * max(0, step - warm) / max(1, len(order) - warm))
        )
        opt.param_groups[0]["lr"] = args.lr * factor
        if args.bridge:
            opt.param_groups[1]["lr"] = acoustic.RATE * factor
        group = [r for pair in block[rank::world] for r in pair]
        waves = a.samples(group, pcm)
        seen += sum(map(len, waves))
        # Alternate the offset each epoch so that language and noise type vary.
        views = a.batch(
            group,
            waves,
            fe,
            tok,
            model.config,
            "cuda",
            step + rank + (step - 1) // len(blocks),
        )
        stats = update(runner, params, opt, views, group, world, nccl, args.clean_only)
        if rank == 0:
            report["trace"].append(dict(step=step, lr=args.lr * factor, **stats))
            if step <= 2 or step % 30 == 0:
                print(
                    step,
                    round(stats["loss"], 5),
                    round(stats["grad"], 4),
                    round(time.monotonic() - clock, 1),
                    flush=True,
                )
        if step not in goals:
            continue
        dev_score = development(runner, dev, pcm, rank, world)
        if any(p._version != v or p.grad is not None for p, v in frozen):
            raise ValueError("Base changed")
        flat = torch.cat([p.detach().flatten() for p in params.values()]).cpu().numpy()
        check = hashlib.sha256(flat.tobytes()).hexdigest()
        digests = [None] * world
        total = torch.tensor(seen)
        peak = torch.tensor(torch.cuda.max_memory_allocated())
        if world > 1:
            dist.all_reduce(total)
            dist.all_gather_object(digests, check)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        else:
            digests[0] = check
        if len(set(digests)) != 1:
            raise ValueError("Replica mismatch")
        if step == len(order) and int(total) != ident["train_samples"] * args.epochs:
            raise ValueError("Training coverage")
        if rank == 0:
            digest = save(args.out / str(step), params)
            report["history"].append(
                dict(
                    step=step,
                    sha256=digest,
                    replica=check,
                    samples=int(total),
                    **dev_score,
                )
            )
            report.update(
                best=min(report["history"], key=lambda r: r["objective"]),
                seconds=time.monotonic() - start,
                train_eval_seconds=time.monotonic() - clock,
                complete=step == len(order),
                peak=int(peak),
            )
            tmp = args.out / "report.tmp"
            tmp.write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            tmp.replace(args.out / "report.json")
            print(
                "Dev",
                step,
                dev_score["objective"],
                "best",
                report["best"]["step"],
                flush=True,
            )
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--lr", type=float, default=RATE)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--clean-only", action="store_true")
    cli.add_argument("--host-sync", action="store_true")
    cli.add_argument("--bridge", action="store_true")
    run(cli.parse_args())
