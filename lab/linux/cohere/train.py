"""One fixed 64-step CUDA run for Cohere Transcribe 2. All inputs are local."""

import argparse
import hashlib
import json
import os
import time
import wave
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import numpy as np
import torch
import transformers
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from transformers import CohereAsrFeatureExtractor, CohereAsrV2ForConditionalGeneration

WEIGHTS = "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"
SEED, LR, RANK, ALPHA = 315, 1.5e-4, 4, 8


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 256 or len({r["id"] for r in rows}) != 256:
        raise ValueError("Expected 256 distinct training IDs")
    for row in rows:
        location = (path.parent / row["wav"]).resolve()
        if row["split"] != "train" or not location.is_relative_to(
            path.parent.resolve()
        ):
            raise ValueError("Wrong fold or WAV outside the training folder")
        row["location"] = location
    if len({r["location"] for r in rows}) != 256:
        raise ValueError("Expected distinct WAV paths")
    for i in range(0, 256, 4):
        if sorted(r["language"] for r in rows[i : i + 4]) != ["en", "en", "pt", "pt"]:
            raise ValueError("Expected two English and two Portuguese clips per batch")
    return rows


def sound(row):
    with wave.open(str(row["location"]), "rb") as f:
        n = f.getnframes()
        if f.getparams()[:3] != (1, 2, 16000) or not 320 <= n <= 35 * 16000:
            raise ValueError("Expected mono 16 kHz PCM16 with no chunking")
        pcm = f.readframes(n)
    digest = hashlib.sha256(pcm).hexdigest()
    if len(pcm) != n * 2 or digest != row.get("pcm_sha256", digest):
        raise ValueError("Truncated or changed WAV")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def batch(rows, extractor, tokenizer, config, device, dtype):
    audio = [sound(row) for row in rows]
    feat = extractor(
        audio, sampling_rate=16000, return_attention_mask=True, return_tensors="pt"
    )
    if len(feat.input_features) != len(rows):
        raise ValueError("Unexpected audio chunking")
    inputs, labels = [], []
    for row in rows:
        prompt = (
            "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|"
            + row["language"]
            + "|>"
        )
        prefix = [config.decoder_start_token_id] + tokenizer.encode(
            prompt, add_special_tokens=False
        ).ids
        text = row["normalized"]
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(prefix) != 6 or not ids or tokenizer.decode(ids).strip() != text:
            raise ValueError("Invalid prompt or transcript round trip")
        inputs.append(torch.tensor(prefix + ids))
        labels.append(
            torch.tensor([-100] * (len(prefix) - 1) + ids + [config.eos_token_id])
        )
    pad = nn.utils.rnn.pad_sequence
    x = pad(inputs, batch_first=True, padding_value=config.decoder_config.pad_token_id)
    target = pad(labels, batch_first=True, padding_value=-100)
    return (
        {
            "input_features": feat.input_features.to(device, dtype=dtype),
            "attention_mask": feat.attention_mask.to(device),
            "decoder_input_ids": x.to(device),
            "use_cache": False,
        },
        target.to(device),
        sum(map(len, audio)),
    )


class Update(nn.Module):
    """The two FP32 matrices already have the orientation used by lab/large."""

    def __init__(self, proj):
        super().__init__()
        self.proj = proj
        out_dim, in_dim = proj.weight.shape
        scale = in_dim**-0.5
        self.lora_a = nn.Parameter(
            torch.empty(in_dim, RANK, device=proj.weight.device).uniform_(-scale, scale)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(RANK, out_dim, device=proj.weight.device)
        )

    def forward(self, x):
        base = self.proj(x)
        delta = (x.float() @ self.lora_a) @ self.lora_b
        return base + (delta * (ALPHA / RANK)).to(base.dtype)


def attach(model):
    model.requires_grad_(False)
    for layer in model.model.decoder.layers:
        for name in ("q_proj", "v_proj"):
            setattr(layer.encoder_attn, name, Update(getattr(layer.encoder_attn, name)))
    model.eval()
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def loss(model, features, target):
    logits = model(**features).logits.float()
    values = nn.functional.cross_entropy(
        logits.transpose(1, 2), target, ignore_index=-100, reduction="none"
    )
    return (values.sum(1) / (target != -100).sum(1)).mean()


def step(model, opt, params, features, target):
    opt.zero_grad(set_to_none=True)
    value = loss(model, features, target)
    if not torch.isfinite(value):
        raise RuntimeError("Nonfinite loss")
    value.backward()
    if any(p.grad is None for p in params.values()):
        raise RuntimeError("Disconnected adapter")
    norm = nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("Zero adapter gradient")
    opt.step()
    return value.item(), norm.item()


def save(path, params):
    values = {name: p.detach().cpu().contiguous() for name, p in params.items()}
    if not all(torch.isfinite(p).all() for p in values.values()):
        raise RuntimeError("Nonfinite weights")
    temporary = path.with_suffix(".tmp")
    save_file(values, str(temporary))
    restored = load_file(str(temporary))
    if restored.keys() != values.keys() or not all(
        torch.equal(restored[k], v) for k, v in values.items()
    ):
        raise RuntimeError("Adapter reload failed")
    temporary.replace(path)
    return sha(path)


def train(base, manifest, out):
    if (
        transformers.__version__ != "5.27.1"
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Requires Transformers 5.27.1 and a BF16 CUDA device")
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rows = read_rows(manifest)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.glob("*.safetensors")):
        raise FileExistsError("Choose an empty output directory")
    sources = {
        f: sha(base / f)
        for f in (
            "model.safetensors",
            "config.json",
            "processor_config.json",
            "tokenizer.json",
        )
    }
    if sources["model.safetensors"] != WEIGHTS:
        raise ValueError("Unexpected native Cohere Transcribe 2 weights")
    print("Verified weights and training manifest", flush=True)
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    extractor = CohereAsrFeatureExtractor(
        **json.loads((base / "processor_config.json").read_text())["feature_extractor"]
    )
    extractor.dither = 0.0
    model = (
        CohereAsrV2ForConditionalGeneration.from_pretrained(
            str(base), local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    frozen = [(p, p._version) for p in model.parameters()]
    params = attach(model)
    expected = {
        f"model.decoder.layers.{i}.encoder_attn.{q}_proj.lora_{side}": shape
        for i in range(8)
        for q in ("q", "v")
        for side, shape in (("a", (1024, 4)), ("b", (4, 1024)))
    }
    if {k: tuple(v.shape) for k, v in params.items()} != expected:
        raise RuntimeError("Adapter does not match the S3 layout")
    opt = torch.optim.Adam(params.values(), lr=LR)
    report = {
        "model": "CohereLabs/cohere-transcribe-2.0",
        "sha256": sources,
        "manifest_sha256": sha(manifest),
        "script_sha256": sha(Path(__file__)),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "seed": SEED,
        "rank": RANK,
        "alpha": ALPHA,
        "lr": LR,
        "optimizer": "Adam",
        "grad_clip": 1.0,
        "precision": "BF16 frozen, FP32 adapter",
        "audio_samples": 0,
        "trainable": sum(p.numel() for p in params.values()),
        "batch_size": 4,
        "examples_by_language": {"pt": 128, "en": 128},
        "trace": [],
        "checkpoints": {},
    }
    print("Starting 64 updates", flush=True)
    for i in range(64):
        tick = time.perf_counter()
        inputs, labels, n = batch(
            rows[i * 4 : i * 4 + 4],
            extractor,
            tokenizer,
            model.config,
            "cuda",
            torch.bfloat16,
        )
        value, grad = step(model, opt, params, inputs, labels)
        torch.cuda.synchronize()
        report["audio_samples"] += n
        report["trace"].append(
            {
                "step": i + 1,
                "loss": value,
                "grad_norm": grad,
                "tokens": (labels != -100).sum().item(),
                "seconds": time.perf_counter() - tick,
            }
        )
        if i == 0 or (i + 1) % 8 == 0:
            print(json.dumps(report["trace"][-1]), flush=True)
        if i + 1 in (32, 64):
            if any(
                p.requires_grad or p.grad is not None or p._version != version
                for p, version in frozen
            ):
                raise RuntimeError("Frozen parameter changed")
            name = "adapter.safetensors" if i == 63 else "step32.safetensors"
            report["checkpoints"][name] = save(out / name, params)
            report.update(
                step=i + 1,
                peak_bytes=torch.cuda.max_memory_allocated(),
                seconds=time.perf_counter() - start,
            )
            tmp = out / "report.tmp"
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(out / "report.json")
    print("Finished", report["checkpoints"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    parser.add_argument("--manifest", type=Path, default=Path("/workspace/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/output"))
    args = parser.parse_args()
    train(args.base, args.manifest, args.out)
