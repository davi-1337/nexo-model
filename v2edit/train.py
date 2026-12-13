"""Reproducible conditional editing experiment, with a no-encoder control."""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from edit_actions import actions

from .base import REV, ROOT, sha
from .metrics import reward, score
from .model import Encoder, Ranker, prepare, select

CORPUS = Path(".local/v2/corpus")
SEED = 214


def read(name):
    return [
        json.loads(x) for x in (CORPUS / (name + ".jsonl")).read_text().splitlines()
    ]


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def examples(rows, encoder, veto):
    x, mask, opts = prepare([r["input"] for r in rows], encoder, veto=veto)
    y = torch.zeros(len(rows), dtype=torch.long)
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    for i, (row, items) in enumerate(zip(rows, opts, strict=True)):
        for j, (_, draft, _) in enumerate(items):
            if draft == row["target"]:
                y[i] = j
            rewards[i, j] = reward(row["input"], row["target"], draft)
    return x, mask, y, rewards, opts


def ceiling(rows, data):
    opts = data[-1]
    return {
        "copy": score(rows, [r["input"] for r in rows]),
        "active": sum(len(o) > 1 for o in opts),
        "prior_oracle": sum(
            any(d == r["target"] for _, d, _ in actions(r["input"])[1:]) for r in rows
        ),
        "oracle": int((data[2] != 0).sum()),
        "first": score(rows, [o[int(len(o) > 1)][1] for o in opts]),
    }


def supervised(logits, labels):
    return torch.nn.functional.cross_entropy(logits, labels)


def objective(logits, returns, anchor):
    lp = logits.log_softmax(-1)
    return (lp.exp() * (0.25 * (lp - anchor) - returns)).sum(-1).mean()


def optimizer(m):
    return torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.02)


def update(m, opt, data, idx, anchor=None):
    x, mask, y, r, _ = data
    z = m(x[idx], mask[idx])
    loss = (
        supervised(z, y[idx]) if anchor is None else objective(z, r[idx], anchor[idx])
    )
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite loss")
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    return loss.item()


def save_state(path, m, opt, epoch, identity):
    temp = path.with_suffix(".part")
    torch.save(
        {
            "head": m.state_dict(),
            "optimizer": opt.state_dict(),
            "rng": torch.get_rng_state(),
            "epoch": epoch,
            "identity": identity,
        },
        temp,
    )
    temp.replace(path)


def resume(path, m, opt, identity):
    b = torch.load(path, weights_only=True, map_location="cpu")
    if b["identity"] != identity:
        raise ValueError("Checkpoint does not match data and architecture")
    m.load_state_dict(b["head"])
    opt.load_state_dict(b["optimizer"])
    torch.set_rng_state(b["rng"])
    return b["epoch"]


def pilot(data, out):
    x, mask, y, _, _ = data
    pos = torch.where(y != 0)[0][:4]
    neg = torch.where((y == 0) & mask[:, 1])[0][:4]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("Insufficient fit controls")
    ids = torch.cat([pos, neg])
    torch.manual_seed(SEED)
    m = Ranker(True)
    opt = optimizer(m)

    def losses():
        z = m(x[ids], mask[ids])
        yy = y[ids].ne(0).long()
        binary = torch.stack((z[:, 0], torch.logsumexp(z[:, 1:], -1)), 1)
        return [float(supervised(binary, l).detach()) for l in (yy, yy.flip(0))]

    before = losses()
    for _ in range(15):
        update(m, opt, data, ids)
    tmp = out / "resume.pt"
    save_state(tmp, m, opt, 15, "pilot")
    for _ in range(15):
        update(m, opt, data, ids)
    restored = Ranker(True)
    opt = optimizer(restored)
    assert resume(tmp, restored, opt, "pilot") == 15
    for _ in range(15):
        update(restored, opt, data, ids)
    after = losses()
    equal = all(
        torch.equal(v, w)
        for v, w in zip(m.parameters(), restored.parameters(), strict=True)
    )
    if not equal or after[0] >= before[0] or after[1] <= after[0]:
        raise ValueError("Pilot failed")
    return {"n": len(ids), "initial": before, "final": after, "exact_resume": equal}


def indices(data, epoch):
    ids = torch.where(data[1].sum(1) > 1)[0].tolist()
    random.Random(SEED + epoch).shuffle(ids)
    return [ids[k : k + 32] for k in range(0, len(ids), 32)]


def train_branch(out, contextual, data, identity, branch, epochs, base=None):
    torch.manual_seed(SEED)
    m = Ranker(contextual)
    opt = optimizer(m)
    path = out / (branch + ".pt")
    start = 0
    anchor = None
    if base is not None:
        resume(base, m, opt, identity + "/warm")
        if branch == "reward":
            with torch.no_grad():
                anchor = m(*data[:2]).log_softmax(-1)
    tag = identity + "/" + branch
    curve = out / (branch + ".json")
    losses = []
    if path.exists():
        start = resume(path, m, opt, tag)
        losses = json.loads(curve.read_text())[:start]
    for epoch in range(start, epochs):
        batches = indices(data, epoch + (20 if base else 0))
        losses.append(
            sum(update(m, opt, data, b, anchor) * len(b) for b in batches)
            / sum(map(len, batches))
        )
        write(curve, losses)
        save_state(path, m, opt, epoch + 1, tag)
    return m


def evaluate(m, rows, data):
    x, mask, _, _, opts = data
    with torch.no_grad():
        prob = m(x, mask).softmax(-1)
    return [
        dict(
            threshold=t,
            **score(
                rows, [o[j][1] for o, j in zip(opts, select(prob, t), strict=True)]
            ),
        )
        for t in (0.5, 0.7, 0.85, 0.95)
    ]


def rank(d):
    return d["utility"], d["keep"], d["threshold"]


def run(args):
    global SEED
    SEED = args.seed
    torch.set_num_threads(3)
    out = ROOT / args.run
    out.mkdir(parents=True, exist_ok=True)
    paths = ["train", "barali-aux", "dev", "barali-dev"]
    hashes = {k: sha(CORPUS / (k + ".jsonl")) for k in paths}
    code = {
        p.name: sha(p)
        for p in [
            Path("edit_actions.py"),
            Path("cleanup.py"),
            *map(
                Path,
                [
                    "v2edit/" + p + ".py"
                    for p in ["base", "actions", "train", "metrics", "model"]
                ],
            ),
        ]
    }
    train, aux, dev, extra = map(read, paths)
    dev = dev + extra
    assert not ({r["input"] for r in train + aux} & {r["input"] for r in dev})
    start = time.perf_counter()
    enc = Encoder(args.device)
    report = {
        "data": hashes,
        "code": code,
        "seed": SEED,
        "fit_veto": args.fit_veto,
        "device": args.device,
        "torch": str(torch.__version__),
        "base": REV,
    }
    val = examples(dev, enc, args.fit_veto)
    report["dev"] = ceiling(dev, val)
    print("Development", report["dev"], flush=True)
    if report["dev"]["oracle"] < 0.1 * report["dev"]["copy"]["edit"]:
        raise ValueError("Poor coverage")
    results = []
    for group, rows in [("strict", train), ("expanded", train + aux)]:
        folder = out / group
        folder.mkdir(exist_ok=True)
        data = examples(rows, enc, args.fit_veto)
        info = report[group] = {
            "ceiling": ceiling(rows, data),
            "pilot": pilot(data, folder),
        }
        print(group, info, flush=True)
        for use in (False, True):
            kind = "context" if use else "lexical"
            work = folder / kind
            work.mkdir(exist_ok=True)
            tag = json.dumps(
                [hashes, code, group, kind, SEED, args.device, args.fit_veto],
                sort_keys=True,
            )
            train_branch(work, use, data, tag, "warm", 20)
            for branch in ["supervised", "reward"]:
                m = train_branch(work, use, data, tag, branch, 10, work / "warm.pt")
                grid = evaluate(m, dev, val)
                info[kind + "-" + branch] = grid
                best = max(grid, key=rank)
                cfg = dict(
                    best,
                    group=group,
                    contextual=use,
                    branch=branch,
                    base=REV,
                    parameters=sum(v.numel() for v in m.parameters()),
                )
                print(cfg, flush=True)
                results.append((cfg, copy.deepcopy(m.state_dict())))
        del data

    # Conservative gates apply to architecture, reward and expanded training separately.
    def winner(group, use):
        sup, rl = [
            it
            for it in results
            if it[0]["group"] == group and it[0]["contextual"] == use
        ]
        return promote(sup, rl)

    top = promote(winner("strict", False), winner("strict", True))
    expanded = promote(winner("expanded", False), winner("expanded", True))
    chosen = promote(top, expanded)
    for name, pair in [
        ("selected", chosen),
        ("contextual", promote(winner("strict", True), winner("expanded", True))),
    ]:
        dest = out / name
        dest.mkdir(exist_ok=True)
        cfg, weights = pair
        save_file(weights, dest / "model.safetensors")
        report[name] = dict(cfg, sha256=sha(dest / "model.safetensors"))
        write(dest / "config.json", report[name])
    report["wall_s"] = time.perf_counter() - start
    write(out / "report.json", report)
    print("Frozen", report["selected"], report["wall_s"])


def promote(old, new):
    return (
        new
        if new[0]["utility"] >= old[0]["utility"] + 3
        and new[0]["keep"] >= old[0]["keep"]
        else old
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    a.add_argument("--run", default="run1")
    a.add_argument("--fit-veto", action="store_true")
    a.add_argument("--seed", type=int, default=214)
    run(a.parse_args())
