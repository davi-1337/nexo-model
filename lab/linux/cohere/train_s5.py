"""S5. Distill clean predictions into a noise-robust LoRA without flattening text style."""

import argparse
import json
import time
from pathlib import Path

import train as t
from train import nn, np, torch

MANIFEST = "0138d56c49b79d8eadfcfed0648ba22e0d4f72619e2d6a4a0566235a6cc921ea"
TRAIN = "74a96a06d8cb6a8cda8c7c78c2ab1c807f1a2af8d01949065c5ed19f70bccf7d"
SNR = (9, 13, 18, 24)
SEED = 505
LR = 0.00015


class Switch(t.Update):
    enabled = True

    def forward(self, x):
        if self.enabled:
            return super().forward(x)
        return self.proj(x)


def attach(model):
    model.requires_grad_(False)
    switches = []
    for layer in model.model.decoder.layers:
        for name in ("q_proj", "v_proj"):
            update = Switch(getattr(layer.encoder_attn, name))
            setattr(layer.encoder_attn, name, update)
            switches.append(update)
    model.eval()
    return switches, {k: p for k, p in model.named_parameters() if p.requires_grad}


def prepare(rows, extractor, tokenizer, config, device, dtype, index):
    clean, target, n = t.batch(rows, extractor, tokenizer, config, device, dtype)
    rng = np.random.default_rng(SEED + index)
    noisy = []
    for j, row in enumerate(rows):
        x = t.sound(row).astype(np.float64)
        noise = rng.standard_normal(len(x))
        snr = SNR[(index + j) % len(SNR)]
        noise *= np.sqrt(np.mean(x * x) / np.mean(noise * noise)) * 10 ** (-snr / 20)
        y = x + noise
        noisy.append((y / max(1.0, float(np.abs(y).max()))).astype(np.float32))
    augmented = extractor(
        noisy, sampling_rate=16000, return_attention_mask=True, return_tensors="pt"
    )
    data = {
        **clean,
        "input_features": augmented.input_features.to(device=device, dtype=dtype),
    }
    if data["input_features"].shape != clean["input_features"].shape or not torch.equal(
        augmented.attention_mask.to(device), clean["attention_mask"]
    ):
        raise ValueError("Unaligned clean and noisy frames")
    return clean, data, target, n


def anchor(model, switches, inputs):
    for block in switches:
        block.enabled = False
    try:
        with torch.no_grad():
            return model(**inputs).logits.float().softmax(-1)
    finally:
        for block in switches:
            block.enabled = True


def average(cost, mask):
    return ((cost * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()


def step(model, switches, opt, params, clean, noisy, target):
    opt.zero_grad(set_to_none=True)
    reference = anchor(model, switches, clean)
    mask = target.ne(-100)
    # Preserve the full distribution when the base prefers a digit, punctuation
    # or a spelling absent from the normalized reference.
    match = (
        mask & reference.argmax(-1).eq(target) & target.ne(model.config.eos_token_id)
    )
    match &= mask.long().cumsum(1) > 1
    clean_log = model(**clean).logits.float().log_softmax(-1)
    preserve = average(
        nn.functional.kl_div(clean_log, reference, reduction="none").sum(-1), mask
    )
    (0.2 * preserve).backward()
    noisy_log = model(**noisy).logits.float().log_softmax(-1)
    robust = average(
        nn.functional.kl_div(noisy_log, reference, reduction="none").sum(-1), mask
    )
    nll = nn.functional.nll_loss(
        noisy_log.transpose(1, 2), target, ignore_index=-100, reduction="none"
    )
    confirmed = average(nll, match)
    objective = 0.6 * robust + 0.2 * confirmed
    objective.backward()
    combined = objective.detach() + 0.2 * preserve.detach()
    if not torch.isfinite(combined) or any(p.grad is None for p in params.values()):
        raise RuntimeError("Invalid adapter gradient or loss")
    norm = nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("Zero gradient")
    opt.step()
    return {
        "loss": combined.item(),
        "grad_norm": norm.item(),
        "clean_kl": preserve.item(),
        "noise_kl": robust.item(),
        "confirmed_ce": confirmed.item(),
        "confirmed": match.sum().item(),
        "tokens": mask.sum().item(),
    }


def run(base, manifest, out):
    if (
        t.transformers.__version__ != "5.27.1"
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Expected Transformers 5.27.1 and BF16 CUDA")
    if t.sha(manifest) != MANIFEST or t.sha(Path(t.__file__)) != TRAIN:
        raise ValueError("Wrong inputs")
    rows = t.read_rows(manifest)
    if any(r["license"] != "CC-BY-4.0" for r in rows):
        raise ValueError("Wrong rights")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a new run folder")
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    hashes = {
        k: t.sha(base / k)
        for k in [
            "config.json",
            "processor_config.json",
            "tokenizer.json",
            "model.safetensors",
        ]
    }
    if hashes["model.safetensors"] != t.WEIGHTS:
        raise ValueError("Unexpected checkpoint")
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
    switches, params = attach(model)
    if len(switches) != 16 or sum(p.numel() for p in params.values()) != 131072:
        raise RuntimeError("Wrong projection layout")
    opt = torch.optim.Adam(params.values(), lr=LR)
    report = {
        "study": "S5",
        "sha256": hashes,
        "script_sha256": t.sha(Path(__file__)),
        "train_sha256": TRAIN,
        "manifest_sha256": MANIFEST,
        "model": "CohereLabs/cohere-transcribe-2.0",
        "trainable": 131072,
        "torch": torch.__version__,
        "transformers": t.transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "seed": SEED,
        "lr": LR,
        "alpha": t.ALPHA,
        "rank": t.RANK,
        "snr_db": SNR,
        "optimizer": "Adam",
        "weights": {"clean_kl": 0.2, "noise_kl": 0.6, "confirmed_ce": 0.2},
        "audio_samples": 0,
        "batch_size": 4,
        "examples_by_language": {"pt": 128, "en": 128},
        "trace": [],
        "checkpoints": {},
    }
    print("S5, starting 64 paired updates", flush=True)
    for i in range(64):
        tick = time.perf_counter()
        clean, noisy, target, n = prepare(
            rows[i * 4 : i * 4 + 4], fe, tok, model.config, "cuda", torch.bfloat16, i
        )
        stats = step(model, switches, opt, params, clean, noisy, target)
        torch.cuda.synchronize()
        report["audio_samples"] += n
        report["trace"].append(
            dict(step=i + 1, seconds=time.perf_counter() - tick, **stats)
        )
        if i == 0 or (i + 1) % 8 == 0:
            print(report["trace"][-1], flush=True)
        if i + 1 in (32, 64):
            if any(
                p.requires_grad or p.grad is not None or p._version != v
                for p, v in frozen
            ):
                raise RuntimeError("Frozen parameter changed")
            filename = "step32.safetensors" if i == 31 else "adapter.safetensors"
            report["checkpoints"][filename] = t.save(out / filename, params)
            report.update(
                step=i + 1,
                peak_bytes=torch.cuda.max_memory_allocated(),
                seconds=time.perf_counter() - start,
            )
            temp = out / "report.tmp"
            temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temp.replace(out / "report.json")
    print("S5 exported", report["checkpoints"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    parser.add_argument("--manifest", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/s5output"))
    args = parser.parse_args()
    run(args.base, args.manifest, args.out)
