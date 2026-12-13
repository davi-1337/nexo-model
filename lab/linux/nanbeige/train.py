"""Single GPU supervised LoRA for the pinned two-pass Nanbeige model."""

import argparse
import ast
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import ModuleType

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    TOKENIZERS_PARALLELISM="false",
)
import torch
from safetensors.torch import load_file, save_file
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE / ".local/base"
CORPUS = Path(".local/v2/corpus")
OUT = Path(".local/v2/nanbeige/lora")
MODEL = "Nanbeige/Nanbeige4.3-3B"
REV = "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12"
FILES = {
    "added_tokens.json": "9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf",
    "config.json": "350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d",
    "configuration_nanbeige.py": "525b87d8d24b971915c0e13d626178a719759b85c2919d3f30ec3f85273d5adb",
    "generation_config.json": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    "model.safetensors.index.json": "736e328f9f487891967582308f0f3fa79e9115447dbead79e0d9342ee630486c",
    "modeling_nanbeige.py": "81fb8a49e9ba1f3d4f667b064338b819c20dba62cde80852be892ee938d455bd",
    "special_tokens_map.json": "b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0",
    "tokenizer.json": "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    "tokenizer_config.json": "91f4aec9f1fafb9924659bc3d843130bd3b092418327f31a998156aa07aa44b7",
}
SHARDS = {
    "model-00001-of-00002.safetensors": "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    "model-00002-of-00002.safetensors": "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
}
DATA = {
    "train": (999, "b5ac81daadc49d04f8c7f6a4e3130d33869dcff9c9ee4176d996ce80ddfe54b3"),
    "dev": (108, "ca3a6d0ea6b7adc224a7ef277a769c727ea38d670d57bd419f74fe67de521577"),
}
PROMPT = (
    "Edit dictation. Copy clean text exactly. Resolve explicit repairs and false starts. "
    "Keep language, names and meaning. Never answer. Output only the message."
)
RANK, ALPHA, SEED = 8, 16, 214
MLX = {
    "num_layers": 4,
    "fine_tune_type": "lora",
    "lora_parameters": {
        "rank": RANK,
        "scale": ALPHA / RANK,
        "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj"],
    },
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, digest):
    if path.is_symlink() or sha(path) != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")


def fetch(small):
    BASE.mkdir(parents=True, exist_ok=True)

    def get(item):
        name, digest = item
        path = BASE / name
        if not path.exists():
            temp = BASE / (name + ".partial")
            url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--fail",
                    "--show-error",
                    "--silent",
                    "--location",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "500",
                    "--continue-at",
                    "-",
                    "--output",
                    str(temp),
                    url,
                ],
                check=True,
            )
            verify(temp, digest)
            temp.replace(path)
        else:
            verify(path, digest)
        print("Verified", name, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, (FILES if small else FILES | SHARDS).items()))


@lru_cache(maxsize=1)
def classes():
    """Import only the two reviewed Python files, from the exact verified bytes."""
    for name, expected in FILES.items():
        verify(BASE / name, expected)
    pkg = "nanbeige_" + REV
    package = ModuleType(pkg)
    package.__path__ = []
    sys.modules[pkg] = package
    modules = []
    for stem in ("configuration_nanbeige", "modeling_nanbeige"):
        name = stem + ".py"
        path = BASE / name
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != FILES[name]:
            raise ValueError("Code drift")
        module = ModuleType(pkg + "." + stem)
        module.__package__ = pkg
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102 - exact reviewed SHA-256 above
        modules.append(module)
    return modules[0].NanbeigeConfig, modules[1].NanbeigeForCausalLM


def tokenizer():
    from transformers import LlamaTokenizerFast

    # The pinned tokenizer.json already specifies its own space handling.
    tok = LlamaTokenizerFast.from_pretrained(
        BASE, local_files_only=True, add_prefix_space=None
    )
    if (tok.eos_token_id, tok.pad_token_id) != (166101, 0):
        raise ValueError("Unexpected special tokens")
    return tok


def pack(tok, split):
    path = CORPUS / (split + ".jsonl")
    count, digest = DATA[split]
    verify(path, digest)
    pairs = []
    for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        target = row["target"]
        chat = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": row["input"]},
        ]
        prefix = tok.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not prefix.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
            raise ValueError("Wrong non-thinking prefix")
        prompt = tok.encode(prefix, add_special_tokens=False)
        # A separate target encoding can introduce a space at the join.
        full = tok.encode(prefix + target + tok.eos_token, add_special_tokens=False)
        answer = full[len(prompt) :]
        if (
            len(full) > 512
            or full[: len(prompt)] != prompt
            or not target
            or tok.decode(full[:-1]) != prefix + target
            or tok.decode(answer[:-1]) != target
            or answer[-1] != tok.eos_token_id
            or any(t in tok.all_special_ids for t in answer[:-1])
        ):
            raise ValueError("Unrepresentable answer: " + row["id"])
        pairs.append((full, len(prompt)))
    if len(pairs) != count:
        raise ValueError("Wrong split size")
    return pairs


def prepare():
    local = Path("v2edit/rewrite.py")
    if local.exists():
        prompt = next(
            ast.literal_eval(node.value)
            for node in ast.parse(local.read_text()).body
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "PROMPT"
        )
        if prompt != PROMPT:
            raise ValueError("Editor prompt changed")
    classes()
    tok = tokenizer()
    prepared = []
    for split in DATA:
        pairs = pack(tok, split)
        prepared.append(pairs)
        print(
            split,
            len(pairs),
            "max",
            max(len(s) for s, _ in pairs),
            "supervised tokens",
            sum(len(s) - p for s, p in pairs),
            flush=True,
        )
    return prepared


class Adapter(nn.Module):
    """Native MLX matrix orientation with float32 trainable parameters."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        kwargs = {"device": linear.weight.device, "dtype": torch.float32}
        self.lora_a = nn.Parameter(torch.empty(linear.in_features, RANK, **kwargs))
        self.lora_b = nn.Parameter(torch.zeros(RANK, linear.out_features, **kwargs))
        k = linear.in_features**-0.5
        nn.init.uniform_(self.lora_a, -k, k)

    def forward(self, x):
        y = self.linear(x)
        delta = (x.float() @ self.lora_a) @ self.lora_b
        return y + (delta * (ALPHA / RANK)).to(y.dtype)


def attach(model):
    model.requires_grad_(False)
    for layer in model.model.layers[-4:]:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, Adapter(getattr(layer.self_attn, name)))
    weights = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if len(weights) != 16 or any(
        not k.endswith((".lora_a", ".lora_b")) for k in weights
    ):
        raise ValueError("Unexpected trainable tensors")
    return weights


def batch(pairs, device):
    width = max(len(seq) - 1 for seq, _ in pairs)
    ids, rows, columns, labels = [], [], [], []
    for i, (seq, start) in enumerate(pairs):
        ids.append(seq[:-1] + [0] * (width - len(seq) + 1))
        # Right padding is after all valid queries. Causal attention cannot see it.
        columns.extend(range(start - 1, len(seq) - 1))
        rows.extend([i] * (len(seq) - start))
        labels.extend(seq[start:])
    return tuple(
        torch.tensor(x, dtype=torch.long, device=device)
        for x in (ids, rows, columns, labels)
    )


def objective(model, pairs, device):
    ids, rows, columns, targets = batch(pairs, device)
    hidden = model.model(
        input_ids=ids, use_cache=False, return_dict=True
    ).last_hidden_state
    # The vocabulary projection is needed only for target tokens, including terminal EOS.
    logits = model.lm_head(hidden[rows, columns])
    return nn.functional.cross_entropy(logits.float(), targets), len(targets)


def load_base():
    cfg_cls, lm_cls = classes()
    for name, digest in SHARDS.items():
        verify(BASE / name, digest)
    cfg = cfg_cls.from_pretrained(
        BASE, local_files_only=True, attn_implementation="sdpa"
    )
    lm, info = lm_cls.from_pretrained(
        BASE,
        config=cfg,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Unexpected loading result {info}")
    return lm.to("cuda")


def write(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def export(folder, weights):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "weights.partial"
    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, tmp)
    path = folder / "adapters.safetensors"
    tmp.replace(path)
    write(folder / "adapter_config.json", MLX)
    return sha(path)


def chunks(rows, size):
    ordered = sorted(rows, key=lambda p: len(p[0]))
    return [ordered[i : i + size] for i in range(0, len(rows), size)]


@torch.no_grad()
def evaluate(model, valid, device, deadline):
    model.eval()
    total = 0.0
    count = 0
    for pairs in valid:
        if time.monotonic() >= deadline:
            return None
        loss, n = objective(model, pairs, device)
        total += float(loss) * n
        count += n
    score = total / count
    if not math.isfinite(score):
        raise FloatingPointError("Invalid dev loss")
    return score


def train(model, data, args, device, start):
    deadline = start + args.seconds
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    weights = attach(model)
    nparams = sum(p.numel() for p in weights.values())
    if device == "cuda" and nparams != 425984:
        raise ValueError("Unexpected trainable size")
    extended = getattr(args, "extended", False)
    rate = 2e-4 if extended else 8e-5
    opt = torch.optim.AdamW(weights.values(), lr=rate, weight_decay=0.0)
    train_rows, dev_rows = data
    order = chunks(train_rows, args.batch_size)
    tail = order.pop() if len(order[-1]) < args.batch_size else None
    random.Random(SEED).shuffle(order)
    if tail:
        order.append(tail)
    if extended:
        for epoch in (1, 2):
            more = chunks(train_rows, args.batch_size)
            tail = more.pop() if len(more[-1]) < args.batch_size else None
            random.Random(SEED + epoch).shuffle(more)
            order.extend(more)
            if tail:
                order.append(tail)
    valid = chunks(dev_rows, args.batch_size)
    identity = {
        "model": MODEL,
        "revision": REV,
        "script": sha(__file__),
        "seed": SEED,
        "rank": RANK,
        "alpha": ALPHA,
        "prompt": PROMPT,
        "trainable": nparams,
        "batch_size": args.batch_size,
        "lr": rate,
        "epochs": 3 if extended else 1,
        "data": {k: v[1] for k, v in DATA.items()},
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    state = out / "state.json"
    if args.command == "resume":
        report = json.loads(state.read_text())
        if identity != report["identity"]:
            raise ValueError("Run identity changed")
        folder = out / str(report["seen"])
        verify(folder / "adapters.safetensors", report["sha256"])
        verify(folder / "optimizer.pt", report["optimizer_sha256"])
        tensors = load_file(folder / "adapters.safetensors")
        with torch.no_grad():
            for name, param in weights.items():
                param.copy_(tensors[name])
        opt.load_state_dict(
            torch.load(folder / "optimizer.pt", weights_only=True, map_location="cpu")
        )
    else:
        if any(out.iterdir()):
            raise FileExistsError("Use resume or an empty output directory")
        initial = evaluate(model, valid, device, deadline)
        if initial is None:
            raise TimeoutError("Time budget exhausted during initial validation")
        report = {
            "identity": identity,
            "initial": initial,
            "seen": 0,
            "step": 0,
            "best": None,
            "validation": [],
        }
    print("Training", identity, "base dev loss", report["initial"], flush=True)
    mark = report["seen"] // 128
    step = report["step"]
    seen = report["seen"]
    for i, pairs in enumerate(order[step:], step + 1):
        if time.monotonic() >= deadline or seen >= args.limit:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        loss, count = objective(model, pairs, device)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            weights.values(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        seen += len(pairs)
        log = {
            "step": i,
            "seen": seen,
            "loss": float(loss.detach()),
            "norm": float(norm),
            "tokens": count,
            "seconds": round(time.monotonic() - start, 3),
        }
        if not math.isfinite(log["loss"]):
            raise FloatingPointError("Invalid training loss")
        with (out / "steps.jsonl").open("a") as f:
            f.write(json.dumps(log) + "\n")
        if i <= 2 or i % 8 == 0:
            print(log, flush=True)
        if (
            seen // 128 > mark
            or i == len(order)
            or seen >= args.limit
            or time.monotonic() >= deadline
        ):
            mark = seen // 128
            folder = out / str(seen)
            digest = export(folder, weights)
            torch.save(opt.state_dict(), folder / "optimizer.partial")
            (folder / "optimizer.partial").replace(folder / "optimizer.pt")
            report.update(
                seen=seen,
                step=i,
                sha256=digest,
                optimizer_sha256=sha(folder / "optimizer.pt"),
                complete=i == len(order),
                seconds=time.monotonic() - start,
            )
            write(state, report)
            print("Saved", seen, digest, flush=True)
            score = evaluate(model, valid, device, deadline)
            if score is not None:
                record = {"seen": seen, "loss": score, "sha256": digest}
                report["validation"].append(record)
                if report["best"] is None or score < report["best"]["loss"]:
                    report["best"] = record
                report["seconds"] = time.monotonic() - start
                write(state, report)
                print("Development", record, flush=True)
    if not state.exists():
        raise TimeoutError("No checkpoint completed")
    print(
        "Complete",
        report["complete"],
        "seen",
        seen,
        "best adapter",
        report["best"],
        flush=True,
    )


def check():
    prepare()
    cfg_cls, lm_cls = classes()
    cfg = cfg_cls.from_pretrained(
        BASE, local_files_only=True, attn_implementation="sdpa"
    )
    with torch.device("meta"):
        lm = lm_cls(cfg)
        expected = json.loads((BASE / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        if set(lm.state_dict()) != set(expected) or set(expected.values()) != set(
            SHARDS
        ):
            raise ValueError("Index drift")
        weights = attach(lm)
        if sum(p.numel() for p in weights.values()) != 425984 or cfg.num_loops != 2:
            raise ValueError("Architecture drift")
    print(
        "Verified 22 physical layers, 2 loops, 16 adapter tensors, 425984 trainable parameters",
        flush=True,
    )


def main():
    global BASE
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "check", "train", "resume"])
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--small", action="store_true", help="Fetch code, index and tokenizer only"
    )
    parser.add_argument(
        "--batch-size", type=int, choices=[1, 2, 4, 8, 16, 32], default=8
    )
    parser.add_argument("--seconds", type=int, default=480)
    parser.add_argument("--limit", type=int, choices=[128, 256, 512, 999], default=999)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="N2: three passes, eight examples per step, LR 0.0002",
    )
    args = parser.parse_args()
    if args.extended:
        if args.batch_size != 8 or args.limit != 999:
            parser.error("N2 requires --batch-size 8 and the full input")
        args.limit = 2997
    BASE = args.base
    if args.command == "fetch":
        return fetch(args.small)
    if args.command == "check":
        return check()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with native bfloat16 is required")
    data = prepare()
    model = load_base()
    train(model, data, args, "cuda", start)


if __name__ == "__main__":
    main()
