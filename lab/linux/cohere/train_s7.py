"""S7. Parallel noisy-student training on disjoint, balanced public readings."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import train_s6 as s6
from train import nn, np, torch
from transformers.models.cohere_asr.feature_extraction_cohere_asr import EPSILON

t, s, f = s6.t, s6.s, s6.f
dist = torch.distributed
SEED = 707
LR = 7.5e-5
CONDITIONS = ("clean", "white_10", "smooth_16", "white_22")


def layout(rows, batch, world):
    if batch < 2 or batch % 2 or len(rows) % (batch * world):
        raise ValueError("Need an even batch size and complete global batches")
    order = {}
    for lang in ("pt", "en"):
        part = [r for r in rows if r["language"] == lang]
        if len(part) != len(rows) // 2:
            raise ValueError("Expected balanced language counts")
        order[lang] = sorted(part, key=lambda r: (r["samples"], r["id"]))
    # Each global batch is length-bucketed. Keep both languages on every device.
    pairs = list(zip(order["pt"], order["en"], strict=True))
    n = batch * world // 2
    blocks = [pairs[i : i + n] for i in range(0, len(pairs), n)]
    random.Random(SEED).shuffle(blocks)
    return blocks


def verify_manifest(data):
    src = data / "train.jsonl"
    rows = [json.loads(line) for line in src.read_text().splitlines()]
    if any(r["split"] != "train" or not r["normalized"] for r in rows):
        raise ValueError("Refusing nontraining or empty targets")
    for key in ("id", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    total = sum(r["samples"] for r in rows)
    if total <= 100 * 3600 * 16000:
        raise ValueError("Insufficient distinct training audio")
    end = 0
    for r in sorted(rows, key=lambda r: r["offset"]):
        if r["offset"] != end or not 16000 <= r["samples"] <= 30 * 16000:
            raise ValueError("Invalid packed audio")
        end += r["samples"]
    pcm = np.memmap(data / "audio.pcm", dtype="<i2", mode="r")
    if len(pcm) != total:
        raise ValueError("Wrong audio file length")
    return rows, pcm


def samples(rows, pcm):
    waves = []
    for r in rows:
        x = pcm[r["offset"] : r["offset"] + r["samples"]]
        if hashlib.sha256(x).hexdigest() != r["sha256"]:
            raise ValueError("Bad PCM in " + str(r["id"]))
        waves.append(torch.from_numpy(np.array(x, copy=True)))
    return waves


def augment(x, mask, index):
    """Keep the clean member of each group. Other members get controlled RMS noise."""
    raw = torch.randn_like(x)
    mode = (torch.arange(len(x), device=x.device) + index) % 4
    smooth = nn.functional.avg_pool1d(raw[:, None, :], 13, 1, 6).squeeze(1)
    noise = torch.where((mode == 2)[:, None], smooth, raw) * mask
    gains = x.new_tensor([0.0, 10**-0.5, 10**-0.8, 10**-1.1])
    rms = torch.sqrt(x.square().sum(1) / noise.square().sum(1).clamp_min(1e-9))
    noisy = x + noise * (gains[mode] * rms)[:, None]
    return noisy / noisy.abs().amax(1, keepdim=True).clamp_min(1.0)


def features(waves, fe, device, index):
    """Run the pinned zero-dither frontend on device for both aligned views."""
    lengths = torch.tensor([len(w) for w in waves], device=device)
    pcm = nn.utils.rnn.pad_sequence(waves, batch_first=True).to(device)
    clean = pcm.float() / 32768
    valid = torch.arange(clean.shape[1], device=device)[None, :] < lengths[:, None]
    raw = torch.cat([clean, augment(clean, valid, index)])
    raw = torch.cat([raw[:, :1], raw[:, 1:] - fe.preemphasis * raw[:, :-1]], dim=1)
    raw.masked_fill_(~valid.repeat(2, 1), 0)
    mel = fe._torch_extract_fbank_features(raw, device=device)
    n = (lengths // fe.hop_length).repeat(2)
    attention = torch.arange(mel.shape[1], device=device)[None, :] < n[:, None]
    mask = attention.unsqueeze(2)
    mel *= mask
    mean = mel.sum(1, keepdim=True) / n[:, None, None]
    diff = mel - mean
    variance = (diff.square() * mask).sum(1, keepdim=True) / (n[:, None, None] - 1)
    result = (diff / (variance.sqrt() + EPSILON)) * mask
    return (*result.to(torch.bfloat16).chunk(2), attention[: len(waves)])


def batch(rows, waves, fe, tok, cfg, device, index):
    clean, noisy, mask = features(waves, fe, device, index)
    inputs, labels = [], []
    for row in rows:
        text = row["normalized"]
        prompt = (
            "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|"
            + row["language"]
            + "|>"
        )
        prefix = [cfg.decoder_start_token_id] + tok.encode(
            prompt, add_special_tokens=False
        ).ids
        ids = tok.encode(text, add_special_tokens=False).ids
        if (
            len(prefix) != 6
            or not 1 <= len(ids) <= 256
            or tok.decode(ids).strip() != text
        ):
            raise ValueError("Bad target " + str(row["id"]))
        inputs.append(torch.tensor(prefix + ids))
        labels.append(torch.tensor([-100] * 5 + ids + [cfg.eos_token_id]))
    pad = nn.utils.rnn.pad_sequence
    common = {
        "attention_mask": mask,
        "decoder_input_ids": pad(
            inputs, batch_first=True, padding_value=cfg.decoder_config.pad_token_id
        ).to(device),
        "use_cache": False,
    }
    return (
        dict(common, input_features=clean),
        dict(common, input_features=noisy),
        pad(labels, batch_first=True, padding_value=-100).to(device),
    )


def synchronize(params, world):
    """Only the small FP32 gradient vector crosses the host bus."""
    if world == 1:
        return
    gradients = [p.grad for p in params.values()]
    packed = torch.cat([g.flatten() for g in gradients]).cpu()
    dist.all_reduce(packed)
    packed = (packed / world).to(gradients[0].device)
    for g, sl in zip(
        gradients, packed.split([g.numel() for g in gradients]), strict=True
    ):
        g.copy_(sl.view_as(g))


def update(model, switches, opt, params, clean, mixed, y, world):
    opt.zero_grad(set_to_none=True)
    teacher = s.anchor(model, switches, clean)
    valid = y.ne(-100)
    agreed = valid & teacher.argmax(-1).eq(y) & y.ne(model.config.eos_token_id)
    agreed &= valid.long().cumsum(1) > 1
    logp = model(**mixed).logits.float().log_softmax(-1)
    kl = s.average(nn.functional.kl_div(logp, teacher, reduction="none").sum(-1), valid)
    nll = nn.functional.nll_loss(
        logp.transpose(1, 2), y, ignore_index=-100, reduction="none"
    )
    ce = s.average(nll, agreed)
    objective = 0.9 * kl + 0.1 * ce
    objective.backward()
    if any(p.grad is None for p in params.values()):
        raise RuntimeError("Incomplete gradient")
    synchronize(params, world)
    norm = nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    opt.step()
    metrics = (
        torch.stack(
            [
                objective.detach(),
                kl.detach(),
                ce.detach(),
                norm,
                valid.sum(),
                agreed.sum(),
            ]
        )
        .double()
        .cpu()
    )
    if world > 1:
        dist.all_reduce(metrics)
        metrics[:4] /= world
    if not torch.isfinite(metrics).all() or not metrics[3]:
        raise RuntimeError("Invalid update")
    return dict(
        zip(
            ("loss", "kl", "ce", "norm", "tokens", "agreed"),
            metrics.tolist(),
            strict=True,
        )
    )


def schedule(step, total):
    warm = min(24, max(total // 10, 1))
    if step <= warm:
        return LR * step / warm
    return LR * (0.55 + 0.45 * math.cos(math.pi * (step - warm) / (total - warm)))


def run(args):
    start = time.monotonic()
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if t.transformers.__version__ != "5.27.1" or int(os.environ["RANK"]) != rank:
        raise RuntimeError("Expected Transformers 5.27.1 on one torchrun node")
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required")
    dist.init_process_group("gloo")
    torch.manual_seed(SEED)
    device = torch.device("cuda", rank)
    rows, pcm = verify_manifest(args.data)
    blocks = layout(rows, args.batch, world)
    if rank == 0:
        args.out.mkdir(exist_ok=False, parents=True)
        for name, sha in s6.BASE.items():
            f.checked(args.base / name, sha)
        f.checked(Path(t.__file__), s.TRAIN)
        f.checked(Path(s.__file__), s6.S5_SCRIPT)
        shutil.copyfile(args.data / "train.jsonl", args.out / "train.jsonl")
        print(
            "Verified",
            len(rows),
            len(pcm) / 57_600_000,
            "hours",
            world,
            "workers",
            flush=True,
        )
    dist.barrier()
    tok = t.Tokenizer.from_file(str(args.base / "tokenizer.json"))
    fe = t.CohereAsrFeatureExtractor(
        **json.loads((args.base / "processor_config.json").read_text())[
            "feature_extractor"
        ]
    )
    fe.dither = 0.0
    model = (
        t.CohereAsrV2ForConditionalGeneration.from_pretrained(
            str(args.base),
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
    )
    frozen = [(p, p._version) for p in model.parameters()]
    switches, params = s.attach(model)
    if len(params) != 32 or sum(p.numel() for p in params.values()) != 131072:
        raise ValueError("Adapter topology mismatch")
    with torch.no_grad():
        initial = torch.cat([p.flatten() for p in params.values()]).cpu()
        dist.broadcast(initial, src=0)
        for p, segment in zip(
            params.values(),
            initial.split([p.numel() for p in params.values()]),
            strict=True,
        ):
            p.copy_(segment.view_as(p))
    torch.manual_seed(SEED + rank + 1)
    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.01)
    if rank == 0:
        report = {
            "study": "S7",
            "model": "CohereLabs/cohere-transcribe-2.0",
            "sha256": s6.BASE,
            "script_sha256": t.sha(Path(__file__)),
            "train_sha256": t.sha(Path(t.__file__)),
            "s5_sha256": t.sha(Path(s.__file__)),
            "manifest_sha256": t.sha(args.out / "train.jsonl"),
            "split": "train",
            "audio_samples": len(pcm),
            "hours": len(pcm) / 57_600_000,
            "examples_by_language": {
                k: sum(r["language"] == k for r in rows) for k in ("en", "pt")
            },
            "samples_by_language": {
                k: sum(r["samples"] for r in rows if r["language"] == k)
                for k in ("en", "pt")
            },
            "trainable": 131072,
            "rank": t.RANK,
            "alpha": t.ALPHA,
            "seed": SEED,
            "lr": LR,
            "batch_size": args.batch * world,
            "world": world,
            "optimizer": "AdamW",
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "transformers": t.transformers.__version__,
            "conditions": CONDITIONS,
            "trace": [],
            "checkpoints": {},
        }
    dist.barrier()
    began = time.monotonic()
    consumed = 0
    for i, block in enumerate(blocks, 1):
        # All-reduce per update. Each waveform belongs to exactly one worker.
        group = [r for pair in block[rank::world] for r in pair]
        waves = samples(group, pcm)
        consumed += sum(map(len, waves))
        inputs = batch(group, waves, fe, tok, model.config, device, i + rank)
        opt.param_groups[0]["lr"] = schedule(i, len(blocks))
        stats = update(model, switches, opt, params, *inputs, world)
        if rank == 0:
            entry = {
                "step": i,
                "seconds": time.monotonic() - began,
                "lr": opt.param_groups[0]["lr"],
                **stats,
            }
            report["trace"].append(entry)
            if i % 16 == 0 or i <= 2 or i == len(blocks):
                print(
                    "update",
                    i,
                    "/",
                    len(blocks),
                    "stats",
                    json.dumps(entry),
                    flush=True,
                )
    count = torch.tensor(consumed, dtype=torch.long)
    dist.all_reduce(count)
    if int(count) != len(pcm):
        raise ValueError("Incomplete audio pass")
    if any(p._version != v or p.requires_grad or p.grad is not None for p, v in frozen):
        raise RuntimeError("Base modified")
    flat = torch.cat([p.detach().flatten() for p in params.values()]).cpu()
    digest = hashlib.sha256(flat.numpy().tobytes()).hexdigest()
    copies = [None] * world
    dist.all_gather_object(copies, digest)
    if len(set(copies)) != 1:
        raise ValueError("Replica divergence")
    peak = torch.tensor(torch.cuda.max_memory_allocated())
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        ckpt = "adapter.safetensors"
        report["checkpoints"][ckpt] = t.save(args.out / ckpt, params)
        report.update(
            step=len(blocks),
            train_seconds=time.monotonic() - began,
            seconds=time.monotonic() - start,
            peak_bytes=int(peak),
            replicas_sha256=copies,
            consumed_samples=int(count),
            complete=True,
        )
        (args.out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            "S7 complete",
            report["hours"],
            report["checkpoints"],
            report["train_seconds"],
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    parser.add_argument("--data", type=Path, default=Path("/workspace/corpus"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/s7output"))
    parser.add_argument("--batch", type=int, default=8)
    run(parser.parse_args())
