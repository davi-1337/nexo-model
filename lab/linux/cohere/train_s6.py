"""Train S6 on selected FLEURS train recordings with the original written targets."""

import argparse
import hashlib
import io
import json
import re
import tarfile
import time
from collections import Counter
from pathlib import Path

import fleurs as f
import soundfile as sf
import train_s5 as s
from train import nn, np, torch

t = f.t
SEED = 606
LR = 0.000125
SOURCES = {
    "pt_br": (
        "8d266b0545b9efb535cd1c37a176b4772c987b53cc88b25b39d5f5eacc409f8b",
        "69a60f2ef2964da22ac38c3fe223a5ff5d59b9d7fb8ccfcc7003737fc7a1f69c",
        "49c6a02a57576f99bd0e6e51aacebfdea9a0bd2cee146e5d20cdceac56e9be9e",
    ),
    "en_us": (
        "3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852",
        "9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec",
        "5f4491948c2bd29ac00f4b8afae2378f0a1dcdde4041b5cd284a80dff01fa9f5",
    ),
}
BASE = {
    "config.json": "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
    "processor_config.json": "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
    "model.safetensors": t.WEIGHTS,
}
QUOTA = {"year": 32, "digits": 64, "comma": 96, "plain": 64}
S5_SCRIPT = "7af67512a3e8767e4bc7f11b37a29128bd0fed03ffd2e3383a49737b03813dc0"


def group(text):
    if re.search(r"\b[12]\d{3}\b", text):
        return "year"
    if re.search(r"\d", text):
        return "digits"
    return "comma" if "," in text else "plain"


def table(data, locale, fold):
    tab = data / f"{locale}-{fold}.tsv"
    if fold == "test" and not tab.exists():
        tab = data / f"{locale}.tsv"
    expected = {
        "train": SOURCES[locale][0],
        "dev": SOURCES[locale][1],
        "test": f.FILES[locale][1],
    }
    f.checked(tab, expected[fold])
    for line in tab.read_text(encoding="utf-8").splitlines():
        sid, name, raw, norm, _, n, _ = line.split("\t")
        yield sid, name, raw, norm, int(n)


def priority(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).digest()


def select(data, tok):
    ids, names, texts = set(), set(), set()
    for locale in SOURCES:
        for fold in ("dev", "test"):
            for sid, name, raw, norm, _ in table(data, locale, fold):
                ids.add(sid)
                names.add(name)
                texts.update([f.normalize(raw), f.normalize(norm)])
    picked = {}
    for locale in SOURCES:
        candidates = sorted(table(data, locale, "train"), key=lambda x: priority(x[1]))
        counts = Counter()
        selected = []
        for sid, name, raw, norm, ns in candidates:
            label = group(raw)
            if counts[label] >= QUOTA[label] or sid in ids or name in names:
                continue
            normalized = f.normalize(raw)
            if normalized in texts or normalized != f.normalize(norm):
                continue
            if (
                not 4 * 16000 <= ns <= 18 * 16000
                or not raw
                or not raw[0].isupper()
                or raw[-1] not in ".?!"
            ):
                continue
            if any(ord(c) >= 512 for c in raw):
                continue
            tokens = tok.encode(raw, add_special_tokens=False).ids
            if not 1 <= len(tokens) <= 100 or tok.decode(tokens) != raw:
                continue
            selected.append(
                {
                    "locale": locale,
                    "sid": sid,
                    "name": name,
                    "raw": raw,
                    "stratum": label,
                    "samples": ns,
                    "split": "train",
                }
            )
            counts[label] += 1
            ids.add(sid)
            names.add(name)
            texts.add(normalized)
        if counts != QUOTA:
            raise ValueError(f"Insufficient {locale} examples: {counts}")
        picked[locale] = sorted(selected, key=lambda r: (r["samples"], r["name"]))
    batches = [
        pt + en
        for pt, en in (
            (picked["pt_br"][i : i + 4], picked["en_us"][i : i + 4])
            for i in range(0, 256, 4)
        )
    ]
    batches.sort(key=lambda b: priority(b[0]["name"]))
    return [r for batch in batches for r in batch]


def manifest(rows):
    return "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows
    )


def load_audio(data, rows, locale):
    archive = data / f"{locale}-train.tar.gz"
    f.checked(archive, SOURCES[locale][2])
    wanted = {row["name"]: row for row in rows if row["locale"] == locale}
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as stream:
        for item in stream:
            name = Path(item.name).name
            if not item.isfile() or name not in wanted:
                continue
            row = wanted[name]
            if "wave" in row or item.size > 16_000_000:
                raise ValueError(f"Duplicate or oversized WAV {name}")
            wave, rate = sf.read(
                io.BytesIO(stream.extractfile(item).read()), dtype="float32"
            )
            if (
                rate != 16000
                or wave.ndim != 1
                or not 16000 <= len(wave) <= 20 * 16000
                or not np.isfinite(wave).all()
            ):
                raise ValueError(f"Invalid WAV {name}")
            if float(np.std(wave)) <= 1e-5:
                raise ValueError(f"Silent WAV {name}")
            row["wave"] = wave
    if not all("wave" in row for row in wanted.values()):
        raise ValueError("Missing training WAV")


def batch(rows, fe, tok, cfg, device):
    waves = [r["wave"] for r in rows]
    feat = fe(
        waves, sampling_rate=16000, return_attention_mask=True, return_tensors="pt"
    )
    if len(feat.input_features) != len(waves):
        raise ValueError("Unexpected chunking")
    inputs, labels, weights = [], [], []
    for row in rows:
        context = (
            "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|"
            + row["locale"][:2]
            + "|>"
        )
        prefix = [cfg.decoder_start_token_id] + tok.encode(
            context, add_special_tokens=False
        ).ids
        ids = tok.encode(row["raw"], add_special_tokens=False).ids
        if len(prefix) != 6 or tok.decode(ids) != row["raw"]:
            raise ValueError("Bad prompt or target")
        strong = [
            int(bool(re.search(r"[0-9.,?!:;]", tok.id_to_token(token))))
            for token in ids
        ]
        inputs.append(torch.tensor(prefix + ids))
        labels.append(torch.tensor([-100] * 5 + ids + [cfg.eos_token_id]))
        weights.append(torch.tensor([0.0] * 5 + [1.0 + v for v in strong] + [1.0]))
    pad = nn.utils.rnn.pad_sequence
    return (
        {
            "input_features": feat.input_features.to(device, dtype=torch.bfloat16),
            "attention_mask": feat.attention_mask.to(device),
            "decoder_input_ids": pad(
                inputs, batch_first=True, padding_value=cfg.decoder_config.pad_token_id
            ).to(device),
            "use_cache": False,
        },
        pad(labels, batch_first=True, padding_value=-100).to(device),
        pad(weights, batch_first=True, padding_value=0.0).to(device),
    )


def step(model, switches, opt, params, inputs, labels, weights):
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        hidden = model.model.encoder(
            inputs["input_features"], attention_mask=inputs["attention_mask"]
        )
    decoder = {k: v for k, v in inputs.items() if k != "input_features"}
    decoder["encoder_outputs"] = hidden
    teacher = s.anchor(model, switches, decoder)
    logp = model(**decoder).logits.float().log_softmax(-1)
    kl = s.average(
        nn.functional.kl_div(logp, teacher, reduction="none").sum(-1), labels.ne(-100)
    )
    nll = nn.functional.nll_loss(
        logp.transpose(1, 2), labels, ignore_index=-100, reduction="none"
    )
    ce = s.average(nll, weights)
    loss = (kl + ce) * 0.5
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is None for p in params.values()):
        raise RuntimeError("Invalid loss or disconnected adapter")
    norm = nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("Zero gradient")
    opt.step()
    return {
        "loss": loss.item(),
        "kl": kl.item(),
        "ce": ce.item(),
        "grad_norm": norm.item(),
        "tokens": labels.ne(-100).sum().item(),
        "emphasized": weights.eq(2).sum().item(),
    }


def run(args):
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    f.checked(Path(t.__file__), s.TRAIN)
    f.checked(Path(s.__file__), S5_SCRIPT)
    f.checked(args.base / "tokenizer.json", BASE["tokenizer.json"])
    tok = t.Tokenizer.from_file(str(args.base / "tokenizer.json"))
    rows = select(args.data, tok)
    index = manifest(rows)
    digest = hashlib.sha256(index.encode()).hexdigest()
    print(
        "S6 training manifest",
        len(rows),
        digest,
        sum(r["samples"] for r in rows) / 16000,
        flush=True,
    )

    if digest != "1d0d1793fdc1292ea907e5099d5b65cdf875338b7a43624f5bfa5575c69ea70b":
        raise ValueError("Training selection drifted from the CPU audit")
    if args.verify_only:
        return
    if (
        t.transformers.__version__ != "5.27.1"
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Expected Transformers 5.27.1 and CUDA BF16")
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        raise FileExistsError("Expected an empty output directory")
    for name, expected in BASE.items():
        f.checked(args.base / name, expected)
    (args.out / "train.jsonl").write_text(index, encoding="utf-8")
    for locale in SOURCES:
        load_audio(args.data, rows, locale)
        print(
            locale,
            "training WAVs loaded",
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    pcm = [hashlib.sha256(row["wave"].tobytes()).digest() for row in rows]
    if len(set(pcm)) != 512:
        raise ValueError("Duplicate training audio")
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
        .to("cuda")
        .eval()
    )
    frozen = [(p, p._version) for p in model.parameters()]
    switches, params = s.attach(model)
    if len(switches) != 16 or sum(p.numel() for p in params.values()) != 131072:
        raise ValueError("Wrong adapter layout")
    opt = torch.optim.Adam(params.values(), lr=LR)
    report = {
        "study": "S6",
        "model": "CohereLabs/cohere-transcribe-2.0",
        "sha256": BASE,
        "script_sha256": t.sha(Path(__file__)),
        "train_sha256": s.TRAIN,
        "s5_sha256": S5_SCRIPT,
        "fleurs_sha256": t.sha(Path(f.__file__)),
        "manifest_sha256": digest,
        "pcm_digest_sha256": hashlib.sha256(b"".join(pcm)).hexdigest(),
        "source": "google/fleurs",
        "revision": f.REV,
        "split": "train",
        "license": "CC-BY-4.0",
        "sources": SOURCES,
        "split_test_tables": {k: v[1] for k, v in f.FILES.items()},
        "examples_by_language": {"pt": 256, "en": 256},
        "per_language_quota": QUOTA,
        "audio_samples": sum(len(r["wave"]) for r in rows),
        "optimizer": "Adam",
        "trainable": 131072,
        "seed": SEED,
        "lr": LR,
        "batch_size": 8,
        "rank": t.RANK,
        "alpha": t.ALPHA,
        "weights": {"clean_kl": 0.5, "written_ce": 0.5},
        "torch": torch.__version__,
        "transformers": t.transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "trace": [],
    }
    train_start = time.perf_counter()
    for i in range(64):
        tick = time.perf_counter()
        data = batch(rows[i * 8 : i * 8 + 8], fe, tok, model.config, "cuda")
        stats = step(model, switches, opt, params, *data)
        torch.cuda.synchronize()
        report["trace"].append(
            {"step": i + 1, "seconds": time.perf_counter() - tick, **stats}
        )
        if i == 0 or (i + 1) % 8 == 0:
            print(report["trace"][-1], flush=True)
    if any(
        p.requires_grad or p.grad is not None or p._version != version
        for p, version in frozen
    ):
        raise RuntimeError("Base parameter changed")
    name = "adapter.safetensors"
    report.update(
        step=64,
        train_seconds=time.perf_counter() - train_start,
        checkpoints={name: t.save(args.out / name, params)},
        peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.perf_counter() - start,
    )
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("S6 exported", report["checkpoints"], report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    parser.add_argument("--data", type=Path, default=Path("/workspace/fleurs"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/s6output"))
    parser.add_argument("--verify-only", action="store_true")
    run(parser.parse_args())
