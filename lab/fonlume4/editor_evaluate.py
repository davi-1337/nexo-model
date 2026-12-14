"""Score inputs with frozen settings. All inference workers receive only IDs and text."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import editor_core as core
import recurrence
from editor_train import attach, t

SIZES = {"dc": 374, "kanso": 1500, "transfer": 144}
LOCK = {
    "dc": "b578b8baf0bee73598446628de66a1bf4b7d4dd428ab2f64e244baac07ef0a89",
    "kanso": "19b60c90fc44f00b45a8451906f56c0c34122b0e8712a6f56a956c980802c096",
    "transfer": "79f1ca371ac68efe477e7b690fd3672b74634b0fffdd4f036fd2806f2c2c9643",
}


def groups(folder, task, tok, previous=False):
    path = folder / (task + "-inputs.jsonl")
    t.verify(path, LOCK[task])
    rows = core.jsonlines(path)
    if not len(rows) == len({r["id"] for r in rows}) == SIZES[task]:
        raise ValueError("Unexpected evaluation inputs")
    batches = []
    dataset = []
    for r in rows:
        assert set(r) == {"id", "input"}
        head = core.prompt(r["input"], core.PREVIOUS if previous else core.PROMPT)
        ids = tok.encode(head, add_special_tokens=False)
        assert ids.count(166101) == 2 and len(ids) < 4096
        dataset.append((r["id"], r["input"], ids))
    dataset.sort(key=lambda r: len(r[-1]))
    # Keep the V3 batch size and cap on the public long-form replay.
    width = 32 if task == "dc" else 24
    for i in range(0, len(dataset), width):
        batch = dataset[i : i + width]
        longest = len(batch[-1][-1])
        cap = 256 if task == "kanso" else max(128, min(2048, longest + 64))
        batches.append((task, i, batch, cap))
    return batches


def configure(model, folder, previous):
    path = folder / "adapters.safetensors"
    if previous:
        t.verify(path, core.C4)
        params = t.attach(model)
        router = None
    else:
        config = json.loads((folder / "adapter_config.json").read_text())
        if config in (core.CONFIG, core.DENSE_CONFIG):
            params = attach(model, dense=config == core.DENSE_CONFIG)
        elif config in [recurrence.config(mode) for mode in recurrence.MODES]:
            params = recurrence.attach(model, config["policy"], checkpointing=False)
        else:
            raise ValueError("Bad adaptation settings")
        router = torch.nn.Linear(model.config.hidden_size, 3, device=model.device)
        router.load_state_dict(load_file(str(folder / "router.safetensors")))
        router.eval()
    state = load_file(str(path))
    assert set(params) == set(state)
    with torch.no_grad():
        for name, p in params.items():
            if state[name].shape != p.shape or not torch.isfinite(state[name]).all():
                raise ValueError(name)
            p.copy_(state[name])
            p.requires_grad_(False)
            if name.endswith((".delta", ".early")):
                p.data = p.to(torch.bfloat16)
    model.eval()
    return router


@torch.inference_mode()
def decode(model, tok, router, batch, cap):
    width = max(len(ids) for _, _, ids in batch)
    x = torch.tensor(
        [[0] * (width - len(ids)) + ids for _, _, ids in batch], device=model.device
    )
    mask = torch.tensor(
        [[0] * (width - len(ids)) + [1] * len(ids) for _, _, ids in batch],
        device=model.device,
    )
    route = []

    def capture(module, args, output):
        # Retain the first prompt's final state, never a generated token.
        if route:
            return
        h = output.last_hidden_state
        if h.shape[1] != width:
            raise ValueError("Unexpected prefill shape")
        h = F.layer_norm(h[:, -1].float(), (h.shape[-1],), eps=1e-5)
        route.append(router(h).softmax(-1))

    hook = model.model.register_forward_hook(capture) if router is not None else None
    try:
        outputs = model.generate(
            input_ids=x,
            attention_mask=mask,
            max_new_tokens=cap,
            use_cache=True,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=166101,
            logits_to_keep=1,
        )
    finally:
        if hook:
            hook.remove()
    probs = route[0].tolist() if router is not None else [None] * len(batch)
    rows = []
    for (idx, source, _), seq, prob in zip(
        batch, outputs[:, width:].tolist(), probs, strict=True
    ):
        ended = 166101 in seq
        if ended:
            seq = seq[: seq.index(166101)]
        raw = tok.decode(seq, skip_special_tokens=False)
        if router is None:
            direct = raw.strip() if ended and raw.strip() else source
            text, action = direct, "generate"
        else:
            direct = raw if ended else source
            text, action = core.resolve(source, raw, prob, ended)
        rows.append(
            {
                "id": idx,
                "output": text,
                "direct": direct,
                "action": action,
                "probabilities": prob,
                "tokens": len(seq),
                "complete": ended,
            }
        )
    return rows


def output_path(folder, task, number):
    return folder / f"{task}-{number:04d}.jsonl"


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    tmp.replace(path)


def select(args):
    if args.previous:
        t.verify(args.weights / "adapters.safetensors", core.C4)
        return args.weights, core.C4
    report = json.loads((args.weights / "report.json").read_text())
    if not report["complete"]:
        raise ValueError("Unfinished training")
    entry = report["best"]
    assert entry == min(report["history"], key=lambda r: r["objective"])
    folder = args.weights / str(entry["step"])
    for name, digest in entry["files"].items():
        t.verify(folder / name, digest)
    return folder, entry["files"]["adapters.safetensors"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=Path("/workspace/nanbeige"))
    cli.add_argument("--tasks", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--previous", action="store_true")
    cli.add_argument("--merge", action="store_true")
    args = cli.parse_args()
    if args.merge:
        for task in args.tasks:
            files = sorted(args.out.glob(task + "-*.jsonl"))
            rows = [r for f in files for r in core.jsonlines(f)]
            ids = {
                r["id"] for r in core.jsonlines(args.data / (task + "-inputs.jsonl"))
            }
            if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
                raise ValueError("Missing or duplicate predictions for " + task)
            for suffix, key in [("", "output"), ("-direct", "direct")]:
                if args.previous and suffix:
                    continue
                write_rows(
                    args.out / (task + suffix + ".pred"),
                    [{"id": r["id"], "output": r[key]} for r in rows],
                )
            write_rows(args.out / (task + ".details"), rows)
            print(task, len(rows), "truncated", sum(not r["complete"] for r in rows))
        return
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    t.BASE = args.base
    folder, digest = select(args)
    args.out.mkdir(parents=True, exist_ok=True)
    t.classes()
    tok = t.tokenizer()
    batches = [
        g for task in args.tasks for g in groups(args.data, task, tok, args.previous)
    ]
    costs = [0] * world
    todo = []
    for task, i, batch, cap in sorted(batches, key=lambda b: -b[3]):
        if output_path(args.out, task, i).exists():
            saved = core.jsonlines(output_path(args.out, task, i))
            assert [(r["id"], r["sha256"]) for r in saved] == [
                (x[0], digest) for x in batch
            ]
            # Scheduling must be invariant to files written by earlier workers.
        ix = min(range(world), key=lambda j: costs[j])
        if ix == rank:
            todo.append((task, i, batch, cap))
        costs[ix] += cap
    model = t.load_base()
    router = configure(model, folder, args.previous)
    start = time.monotonic()
    for task, i, batch, cap in todo:
        path = output_path(args.out, task, i)
        if path.exists():
            continue
        results = decode(model, tok, router, batch, cap)
        write_rows(path, [dict(r, sha256=digest) for r in results])
        print(
            rank, task, i, len(results), round(time.monotonic() - start, 1), flush=True
        )
    print("complete", rank, torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
