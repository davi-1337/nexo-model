"""C3. One pass of bilingual augmentation with replay and truncated recurrent gradients."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import train as t
from safetensors.torch import load_file

SEED = 744
PREVIOUS = "9ad89364adf439e8c997fce4c0bf5957a0e76b191dd54bb2d7670f1bb8084578"
PROMPT_CONFIG = "09df948c11b98a8f97c38998e103a26dbd0c0e930ad8e14fd20101dba3a03fc2"


def tokenize(tok, path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    template = tok.apply_chat_template(
        [
            {"role": "system", "content": t.PROMPT},
            {"role": "user", "content": "AAA_SLOT_IN_UTTERANCE"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert template.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    left, right = template.split("AAA_SLOT_IN_UTTERANCE")
    result = []
    for start in range(0, len(data), 1536):
        chunk = data[start : start + 1536]
        headers = [left + x["input"] + right for x in chunk]
        texts = [
            h + x["target"] + tok.eos_token for h, x in zip(headers, chunk, strict=True)
        ]
        encoded = tok(texts, add_special_tokens=False)["input_ids"]
        for full, x in zip(encoded, chunk, strict=True):
            boundary = full.index(166104) + 3
            if (
                len(full) > 512
                or full.count(166101) != 3
                or not x["target"]
                or full[boundary - 3 : boundary] != [166104, 13, 13]
                or full[-1] != 166101
            ):
                raise ValueError(x["id"])
            result.append((full, boundary))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/workspace"))
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--seconds", type=int, default=1100)
    ap.add_argument("--out", default="c3")
    args = ap.parse_args()
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    start = time.monotonic()
    deadline = start + args.seconds
    out = args.root / args.out
    t.BASE = args.root / "nanbeige"
    t.CORPUS = Path.cwd()
    t.verify(Path("config.json"), PROMPT_CONFIG)
    t.verify(Path("adapters.safetensors"), PREVIOUS)
    cfg = json.loads(Path("config.json").read_text())
    t.PROMPT = cfg["prompt"]
    t.DATA = cfg["splits"]
    t.classes()
    tok = t.tokenizer()
    source = Path("bilingual.jsonl")
    t.verify(source, Path("bilingual.sha256").read_text().split()[0])
    large = tokenize(tok, source)
    assert len(large) > 100000
    replay = t.pack(tok, "train")
    rows = large + replay * 2
    valid = t.chunks(t.pack(tok, "dev"), 16)
    print(
        "Dataset",
        len(large),
        len(rows),
        "max",
        max(len(seq) for seq, _ in rows),
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    model = t.load_base()
    params = t.attach(model)
    old = load_file("adapters.safetensors")
    assert params.keys() == old.keys()
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(old[k])
    # Stop the first pass gradient at the start of the last four blocks.
    # Pass two still attends with the same LoRA weights, with an unchanged forward pass.
    calls = [0]

    def detach(mod, x, kw):
        calls[0] += 1
        if x:
            return (x[0].detach(), *x[1:]), kw
        kw["hidden_states"] = kw["hidden_states"].detach()
        return x, kw

    model.model.layers[-4].register_forward_pre_hook(detach, with_kwargs=True)
    opt = torch.optim.AdamW(params.values(), lr=0.000018, weight_decay=0.01, fused=True)
    frozen = {k: p._version for k, p in model.named_parameters() if not p.requires_grad}
    initial = t.evaluate(model, valid, "cuda", deadline)
    order = t.chunks(rows, args.batch)
    rng.shuffle(order)
    report = {
        "seed": SEED,
        "script": t.sha(Path(__file__)),
        "base": t.REV,
        "source": t.sha(source),
        "start": PREVIOUS,
        "gpu": torch.cuda.get_device_name(),
        "initial": initial,
        "training_examples": len(rows),
        "augmented": len(large),
        "batch": args.batch,
        "validation": [],
        "steps": len(order),
        "torch": str(torch.__version__),
    }
    print("Ready", initial, len(order), time.monotonic() - start, flush=True)
    observed = tokens = 0
    training_start = time.monotonic()
    for step, pairs in enumerate(order, 1):
        if time.monotonic() >= deadline:
            break
        model.train()
        calls[0] = 0
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 4e-6 + 7e-6 * (
            1 + math.cos(math.pi * step / len(order))
        )
        loss, n = t.objective(model, pairs, "cuda")
        loss.backward()
        assert calls[0] == 2
        norm = torch.nn.utils.clip_grad_norm_(
            params.values(), 1, error_if_nonfinite=True
        )
        opt.step()
        observed += len(pairs)
        tokens += n
        if step <= 3 or step % 25 == 0:
            print(
                "step",
                step,
                "seen",
                observed,
                "loss",
                round(float(loss.detach()), 5),
                "norm",
                round(float(norm), 5),
                "s",
                round(time.monotonic() - training_start, 2),
                "peak",
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        if step in (16, 64, len(order)) or step % 128 == 0:
            val = t.evaluate(model, valid, "cuda", deadline)
            if val is None:
                break
            sha = t.export(out / str(step), params)
            assert sha != PREVIOUS
            assert all(
                v._version == frozen[k]
                for k, v in model.named_parameters()
                if not v.requires_grad
            )
            report["validation"].append(
                {"seen": observed, "step": step, "loss": val, "sha256": sha}
            )
            report["best"] = min(report["validation"], key=lambda r: r["loss"])
            report.update(
                complete=step == len(order),
                peak=torch.cuda.max_memory_allocated(),
                seconds=round(time.monotonic() - start, 3),
                tokens=tokens,
            )
            t.write(out / "report.json", report)
            print("validation", step, val, report["best"]["step"], flush=True)


if __name__ == "__main__":
    main()
