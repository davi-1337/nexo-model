"""Paired FLEURS test evaluation with the S5 adapter and a shared frozen encoder."""

import argparse
import io
import json
import re
import tarfile
import time
import traceback
import unicodedata
from collections import Counter
from pathlib import Path

import soundfile as sf
import train as t
import train_s5 as s
from rapidfuzz.distance import Levenshtein
from train import torch

REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
S5 = "f6d922d49cc904765450d861a08b5a63980a8fece4803d2f95a814bed9f4ee45"
FILES = {
    "pt_br": (
        919,
        "4a7b8ae8ce07c355dcd2cf087a6486c7c3ab931d751b9a9218a9ee0cd798964b",
        "968d1b68a90132ca1f044f664866418b0db0351a93601a671d5637016da4f49b",
    ),
    "en_us": (
        647,
        "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca",
        "d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356",
    ),
}
CAP = 192


def checked(path, expected):
    actual = t.sha(path)
    if actual != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}: {actual}")
    return actual


def load(data, locale):
    n, tab, audio = FILES[locale]
    table, archive = data / (locale + ".tsv"), data / (locale + ".tar.gz")
    checked(table, tab)
    checked(archive, audio)
    rows = {}
    for line in table.read_text(encoding="utf-8").splitlines():
        sid, name, raw, ref, _, ns, _ = line.split("\t")
        rows[name] = {"sid": sid, "name": name, "raw": raw, "ref": ref, "ns": int(ns)}
    if len(rows) != n:
        raise ValueError("Incorrect number of distinct WAV names")
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as handle:
        for item in handle:
            name = Path(item.name).name
            if not item.isfile() or name not in rows:
                continue
            if "wave" in rows[name] or item.size > 16_000_000:
                raise ValueError(f"Duplicate or oversized WAV {name}")
            x, rate = sf.read(
                io.BytesIO(handle.extractfile(item).read()), dtype="float32"
            )
            if rate != 16000 or x.ndim != 1 or not len(x) or not t.np.isfinite(x).all():
                raise ValueError(f"Invalid audio {name}")
            rows[name]["wave"] = x
    if any("wave" not in r for r in rows.values()):
        raise ValueError("Incomplete audio archive")
    return sorted(rows.values(), key=lambda r: (len(r["wave"]), r["name"]))


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def score(ref, hyp):
    a, b = normalize(ref), normalize(hyp)
    ops = Counter(e.tag for e in Levenshtein.editops(a.split(), b.split()))
    return {
        "words": len(a.split()),
        "chars": len(a),
        "edits": sum(ops.values()),
        "ins": ops["insert"],
        "sub": ops["replace"],
        "delete": ops["delete"],
        "char_edits": Levenshtein.distance(a, b),
        "empty": int(not b),
        "exact": int(a == b),
    }


@torch.inference_mode()
def pair(model, switches, fe, tok, lang, waves, cap=CAP):
    device = model.device
    feat = fe(
        waves, sampling_rate=16000, return_attention_mask=True, return_tensors="pt"
    )
    mask = feat.attention_mask.to(device)
    hidden = model.model.encoder(
        feat.input_features.to(device, dtype=torch.bfloat16), attention_mask=mask
    )
    context = f"<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|{lang}|>"
    prefix = [model.config.decoder_start_token_id] + tok.encode(
        context, add_special_tokens=False
    ).ids
    if len(prefix) != 6:
        raise ValueError("Unexpected language prompt")
    prompts = torch.tensor([prefix] * len(mask), device=device)
    result = []
    for enabled in (False, True):
        for block in switches:
            block.enabled = enabled
        ids = model.generate(
            encoder_outputs=hidden,
            attention_mask=mask,
            decoder_input_ids=prompts,
            max_new_tokens=cap,
            do_sample=False,
            num_beams=1,
            use_cache=True,
        )
        texts = [[] for _ in waves]
        capped = [0 for _ in waves]
        for (index, _), seq in zip(feat.audio_chunk_index, ids.tolist(), strict=True):
            if seq[: len(prefix)] != prefix:
                raise ValueError("Unexpected prefix in decoder output")
            suffix = seq[len(prefix) :]
            capped[index] += int(model.config.eos_token_id not in suffix)
            texts[index].append(tok.decode(suffix, skip_special_tokens=True).strip())
        if not all(texts):
            raise ValueError("Missing audio chunk")
        result.append([(" ".join(p).strip(), len(p), c) for p, c in zip(texts, capped)])
    return list(zip(*result))


def batches(args, runner, lang, group):
    try:
        return pair(*runner, lang, [r["wave"] for r in group])
    except torch.cuda.OutOfMemoryError:
        if len(group) == 1:
            raise
    torch.cuda.empty_cache()
    n = len(group) // 2
    print("Retrying with smaller batches", n, flush=True)
    return batches(args, runner, lang, group[:n]) + batches(
        args, runner, lang, group[n:]
    )


def run(args, runner, locale, metadata):
    start = time.perf_counter()
    partial = args.out / (locale + ".partial.jsonl")
    dest = args.out / (locale + ".jsonl")
    if dest.exists():
        raise FileExistsError(dest)
    rows = load(args.data, locale)
    print(locale, "loaded", len(rows), flush=True)
    torch.cuda.reset_peak_memory_stats()
    totals = {k: Counter() for k in ("base", "s5")}
    outcomes = Counter(better=0, worse=0, same=0, changed=0)
    with partial.open("x", encoding="utf-8") as writer:
        for offset in range(0, len(rows), args.batch):
            group = rows[offset : offset + args.batch]
            predictions = batches(args, runner, locale[:2], group)
            for row, outputs in zip(group, predictions, strict=True):
                record = {
                    "sid": row["sid"],
                    "name": row["name"],
                    "samples": len(row["wave"]),
                }
                for arm, (text, chunks, capped) in zip(totals, outputs, strict=True):
                    metrics = score(row["ref"], text)
                    metrics.update(chunks=chunks, capped=capped)
                    totals[arm].update(metrics)
                    record[arm] = dict(text=text, **metrics)
                delta = record["s5"]["edits"] - record["base"]["edits"]
                outcomes[
                    "better" if delta < 0 else "worse" if delta > 0 else "same"
                ] += 1
                outcomes["changed"] += int(outputs[0][0] != outputs[1][0])
                print(json.dumps(record, ensure_ascii=False), file=writer)
            writer.flush()
            print(
                locale,
                offset + len(group),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    for metrics in totals.values():
        metrics["wer_pct"] = 100 * metrics["edits"] / metrics["words"]
        metrics["cer_pct"] = 100 * metrics["char_edits"] / metrics["chars"]
    partial.rename(dest)
    summary = dict(
        locale=locale,
        recordings=len(rows),
        sentences=len({r["sid"] for r in rows}),
        seconds=sum(len(r["wave"]) for r in rows) / 16000,
        sample_count_mismatches=sum(len(r["wave"]) != r["ns"] for r in rows),
        seconds_elapsed=time.perf_counter() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        metadata=metadata,
        tsv_sha256=FILES[locale][1],
        audio_sha256=FILES[locale][2],
        predictions_sha256=t.sha(dest),
        paired=outcomes,
        **totals,
    )
    (args.out / (locale + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(locale, json.dumps(dict(paired=outcomes, **totals)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("/workspace/cohere"))
    p.add_argument(
        "--adapter", type=Path, default=Path("/workspace/s5output/adapter.safetensors")
    )
    p.add_argument("--data", type=Path, default=Path("/workspace/fleurs"))
    p.add_argument("--out", type=Path, default=Path("/workspace/fleurs_s5"))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--locales", nargs="+", choices=list(FILES), default=list(FILES))
    args = p.parse_args()
    if args.batch < 1 or t.transformers.__version__ != "5.27.1":
        p.error("Expected a positive batch size and Transformers 5.27.1")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(s.SEED)
    meta = {
        "base_sha256": checked(args.base / "model.safetensors", t.WEIGHTS),
        "adapter_sha256": checked(args.adapter, S5),
        "train_sha256": checked(Path(t.__file__), s.TRAIN),
        "s5_sha256": checked(
            Path(s.__file__),
            "7af67512a3e8767e4bc7f11b37a29128bd0fed03ffd2e3383a49737b03813dc0",
        ),
        "script_sha256": t.sha(Path(__file__)),
        "config_sha256": checked(
            args.base / "config.json",
            "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
        ),
        "tokenizer_sha256": checked(
            args.base / "tokenizer.json",
            "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
        ),
        "processor_sha256": checked(
            args.base / "processor_config.json",
            "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
        ),
        "strength": 1,
        "batch": args.batch,
        "cap": CAP,
        "revision": REV,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": t.transformers.__version__,
        "cuda": torch.version.cuda,
    }
    print(json.dumps(meta), flush=True)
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
        .to("cuda")
        .eval()
    )
    switches, params = s.attach(model)
    weights = t.load_file(str(args.adapter))
    if set(weights) != set(params):
        raise ValueError("Wrong adapter keys")
    with torch.no_grad():
        for key, tensor in weights.items():
            if tensor.shape != params[key].shape:
                raise ValueError(key)
            params[key].copy_(tensor)
    failed = []
    for locale in args.locales:
        try:
            run(args, (model, switches, fe, tok), locale, meta)
        except Exception:  # noqa: BLE001 - report each failed locale and continue
            traceback.print_exc()
            failed.append(locale)
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed locales: {failed}")


if __name__ == "__main__":
    main()
