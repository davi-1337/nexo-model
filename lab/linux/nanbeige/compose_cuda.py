"""C2. Continue a fixed C1 checkpoint with a mixture of short and longer messages."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import train as t
from safetensors.torch import load_file

SEED = 743
INITIAL = "ba51944888d335d83a9ec63f49a0d2f6bf59cc23850e910cae6ab7ccf93a6d6e"
CONFIG = "09df948c11b98a8f97c38998e103a26dbd0c0e930ad8e14fd20101dba3a03fc2"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/workspace/nanbeige"))
    p.add_argument("--out", type=Path, default=Path("/workspace/c2"))
    p.add_argument("--seconds", type=int, default=510)
    args = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    start = time.monotonic()
    end = start + args.seconds
    t.BASE = args.base
    t.CORPUS = Path.cwd()
    t.verify(Path("config.json"), CONFIG)
    t.verify(Path("start.safetensors"), INITIAL)
    settings = json.loads(Path("config.json").read_text())
    t.PROMPT = settings["prompt"]
    t.DATA = settings["splits"]
    train, dev = t.prepare()
    args.out.mkdir(parents=True, exist_ok=False)
    m = t.load_base()
    params = t.attach(m)
    old = load_file("start.safetensors")
    if old.keys() != params.keys():
        raise ValueError("Wrong adapter structure")
    with torch.no_grad():
        for key, w in params.items():
            assert w.shape == old[key].shape and old[key].isfinite().all()
            w.copy_(old[key])
    version = {k: w._version for k, w in m.named_parameters() if not w.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=0.000095, weight_decay=0.01)
    valid = t.chunks(dev, 8)
    rng = random.Random(SEED)
    order = []
    for _ in range(2):
        epoch = t.chunks(train, 8)
        rng.shuffle(epoch)
        order.extend(epoch)
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "seed": SEED,
        "base": t.REV,
        "start_sha256": INITIAL,
        "config_sha256": CONFIG,
        "params": sum(w.numel() for w in params.values()),
        "batch": 8,
        "learning_rate": 0.000095,
        "script": t.sha(Path(__file__)),
        "trainer": t.sha(Path(t.__file__)),
        "initial": t.evaluate(m, valid, "cuda", end),
        "history": [],
        "steps": len(order),
    }
    print("initial", report["initial"], "total steps", len(order), flush=True)
    seen = 0
    for i, batch in enumerate(order, 1):
        if time.monotonic() >= end:
            break
        m.train()
        optimizer.zero_grad(set_to_none=True)
        loss, tokens = t.objective(m, batch, "cuda")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            params.values(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        seen += len(batch)
        if i == 1 or i % 20 == 0:
            print(
                "step",
                i,
                seen,
                round(float(loss.detach()), 6),
                float(norm),
                tokens,
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if i % 64 == 0 or i in [16, 32, len(order) // 2, len(order)]:
            value = t.evaluate(m, valid, "cuda", end)
            if value is None:
                break
            folder = args.out / str(i)
            digest = t.export(folder, params)
            restored = load_file(str(folder / "adapters.safetensors"))
            if digest == INITIAL or any(
                not torch.equal(restored[k], v.detach().cpu())
                for k, v in params.items()
            ):
                raise ValueError("Export mismatch")
            if any(
                w._version != version[k]
                for k, w in m.named_parameters()
                if not w.requires_grad
            ):
                raise ValueError("Frozen weight changed")
            item = {"step": i, "seen": seen, "loss": value, "sha256": digest}
            report["history"].append(item)
            report["best"] = min(report["history"], key=lambda x: x["loss"])
            report["seconds"] = round(time.monotonic() - start, 3)
            report["peak"] = torch.cuda.max_memory_allocated()
            report["complete"] = i == len(order)
            t.write(args.out / "report.json", report)
            print("validation", i, value, report["best"]["step"], flush=True)
    if not report["history"]:
        raise ValueError("No checkpoint")
    print("best", report["best"])


if __name__ == "__main__":
    main()
