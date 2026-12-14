"""Adapt a frozen S7 start to short telephone requests and punctuated readings."""

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import train_s7 as a
from train import nn, np, torch

t, s, s6, f, dist = a.t, a.s, a.s6, a.f, a.dist
ROOT = Path("/workspace")
INITIAL = "f1b4780bc40c02cb7d07970b8df8eb5a044538014d4183b4d1d0dd762e451785"
SELECTION = "b82734d76fb823d071251d2f9325b5c5fa2c00653ab701bd54d22ac53e5c002e"
S7 = "55c57dfb6d73162574adfa27082c6f1630696b8fa53134ce0d9d7f292d538ece"
SEED = 808
RATE = 0.0000625


def step(model, params, switches, opt, views, rows):
    clean, mixed, target = views
    opt.zero_grad(set_to_none=True)
    teacher = s.anchor(model, switches, clean)
    use_written = torch.tensor(
        [r["source"] == "fleurs" for r in rows], device=target.device
    )
    valid = target.ne(-100)
    agreed = teacher.argmax(-1).eq(target) & target.ne(model.config.eos_token_id)
    agreed &= valid.long().cumsum(1) > 1
    mask = valid & (use_written[:, None] | agreed)
    # Do not train the phone subset to reproduce every weak transcription.
    logp = model(**mixed).logits.float().log_softmax(-1)
    nll = nn.functional.nll_loss(
        logp.transpose(1, 2), target, ignore_index=-100, reduction="none"
    )
    kl = nn.functional.kl_div(logp, teacher, reduction="none").sum(-1)
    per_row_kl = (kl * valid).sum(1) / valid.sum(1)
    per_row_ce = (nll * mask).sum(1) / mask.sum(1).clamp_min(1)
    w = torch.where(use_written, 0.42, 0.1)
    value = ((1 - w) * per_row_kl + w * per_row_ce).mean()
    value.backward()
    a.synchronize(params, 8)
    norm = nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
    opt.step()
    v = torch.stack([value.detach(), norm, valid.sum(), mask.sum()]).double().cpu()
    dist.all_reduce(v)
    if not torch.isfinite(v).all() or v[1] <= 0:
        raise RuntimeError("Bad update")
    return {
        "loss": float(v[0] / 8),
        "norm": float(v[1] / 8),
        "targets": int(v[2]),
        "ce_targets": int(v[3]),
    }


def main():
    begin = time.monotonic()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8 and int(os.environ["RANK"]) == rank
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    dist.init_process_group("gloo")
    dest = ROOT / "s8output"
    source = ROOT / "field"
    base = ROOT / "cohere"
    init = ROOT / "s7output/adapter.safetensors"
    lock = ROOT / "speech/voices.jsonl"
    f.checked(init, INITIAL)
    f.checked(lock, SELECTION)
    f.checked(Path(a.__file__), S7)
    rows = [
        json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()
    ]
    origin = [json.loads(line) for line in lock.read_text().splitlines()]
    assert (
        1280 <= len(rows) <= 1536
        and len(rows) % 32 == 0
        and len(rows) == len({r["sha256"] for r in rows})
    )
    selected = {r["id"] for r in rows}
    origin = [r for r in origin if r["id"] in selected]
    assert sum(r["source"] == "minds14" for r in rows) == 512
    assert all(
        all(r[k] == v for k, v in old.items())
        for r, old in zip(rows, origin, strict=True)
    )
    pcm = np.memmap(source / "audio.pcm", dtype="<i2", mode="r")
    assert sum(r["samples"] for r in rows) == len(pcm)
    if rank == 0:
        for k, v in s6.BASE.items():
            f.checked(base / k, v)
        dest.mkdir(exist_ok=False)
        shutil.copyfile(source / "train.jsonl", dest / "train.jsonl")
    dist.barrier()
    blocks = a.layout(rows, 4, 8)
    tok = t.Tokenizer.from_file(str(base / "tokenizer.json"))
    fe = t.CohereAsrFeatureExtractor(
        **json.loads((base / "processor_config.json").read_text())["feature_extractor"]
    )
    fe.dither = 0.0
    model = (
        t.CohereAsrV2ForConditionalGeneration.from_pretrained(
            str(base), local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    frozen = [(p, p._version) for p in model.parameters()]
    switches, params = s.attach(model)
    weights = t.load_file(str(init))
    assert weights.keys() == params.keys()
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])
    opt = torch.optim.AdamW(params.values(), lr=RATE, weight_decay=0.01)
    torch.manual_seed(SEED + rank + 1)
    trace = []
    dist.barrier()
    start = time.monotonic()
    count = 0
    for i, block in enumerate(blocks, 1):
        group = [r for pair in block[rank::8] for r in pair]
        waves = a.samples(group, pcm)
        count += sum(map(len, waves))
        views = a.batch(group, waves, fe, tok, model.config, "cuda", i + rank)
        stats = step(model, params, switches, opt, views, group)
        trace.append({"step": i, **stats})
        if rank == 0 and i % 8 == 0:
            print(trace[-1], flush=True)
    assert all(
        not p.requires_grad and p.grad is None and p._version == v for p, v in frozen
    )
    total = torch.tensor(count)
    dist.all_reduce(total)
    assert int(total) == len(pcm)
    flat = torch.cat([p.detach().flatten() for p in params.values()]).cpu().numpy()
    checks = [None] * 8
    dist.all_gather_object(checks, hashlib.sha256(flat.tobytes()).hexdigest())
    assert len(set(checks)) == 1
    if rank == 0:
        name = "adapter.safetensors"
        digest = t.save(dest / name, params)
        report = {
            "study": "S8",
            "seed": SEED,
            "world": 8,
            "complete": True,
            "step": len(trace),
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "transformers": t.transformers.__version__,
            "sha256": s6.BASE,
            "selection": SELECTION,
            "split": "train",
            "initial": INITIAL,
            "manifest_sha256": t.sha(dest / "train.jsonl"),
            "train_sha256": t.sha(Path(t.__file__)),
            "s5_sha256": t.sha(Path(s.__file__)),
            "s7_sha256": S7,
            "script_sha256": t.sha(Path(__file__)),
            "conditions": a.CONDITIONS,
            "lr": RATE,
            "batch_size": 32,
            "trainable": 131072,
            "hours": len(pcm) / 57600000,
            "consumed_samples": int(total),
            "replicas": checks,
            "samples": {
                lang: sum(r["samples"] for r in rows if r["locale"] == lang)
                for lang in sorted({r["locale"] for r in rows})
            },
            "trace": trace,
            "checkpoints": {name: digest},
            "seconds": time.monotonic() - begin,
            "train_seconds": time.monotonic() - start,
        }
        (dest / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            "S8 complete", digest, report["hours"], report["train_seconds"], flush=True
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
