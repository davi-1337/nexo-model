"""Offline N1 replay, optional output-head compression and plain-text preview."""

import argparse
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import batch_generate, stream_generate
from mlx_lm.tokenizer_utils import SPMStreamingDetokenizer, TokenizerWrapper
from mlx_lm.utils import load_adapters, load_model
from transformers import LlamaTokenizer

from .metrics import paired, score
from .nanbeige_base import BASE, sha, verify
from .rewrite import PROMPT, read, write

OUT = BASE.parent
SMALL = OUT / "compact"
ADAPTER = Path(".local/v2/cloud/nanbeige/999")
DIGEST = "82859cedf951c3ae77c555014c6a76ea52c74c96ed2c8ff01a138ecbd4441878"
WEIGHTS = "model.safetensors"
LIMIT = 96
PROFILES = {"base": (BASE, None), "tuned": (BASE, ADAPTER), "compact": (SMALL, ADAPTER)}


def compact():
    verify()
    SMALL.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((BASE / "config.json").read_text())
    for k in ("quantization", "quantization_config"):
        h = cfg[k]["lm_head"]
        if h != {"bits": 8, "group_size": 128, "mode": "affine"}:
            raise ValueError("Unexpected head")
        h["bits"] = 4
    weights = mx.load(str(BASE / WEIGHTS))
    keys = ["lm_head." + k for k in ("weight", "scales", "biases")]
    parts = [[], [], []]
    for offset in range(0, weights[keys[0]].shape[0], 4096):
        xs = [weights[k][offset : offset + 4096] for k in keys]
        dense = mx.dequantize(*xs, group_size=128, bits=8)
        packed = mx.quantize(dense, group_size=128, bits=4)
        mx.eval(*packed)
        for ps, value in zip(parts, packed, strict=True):
            ps.append(value)
    for k, ps in zip(keys, parts, strict=True):
        weights[k] = mx.concatenate(ps)
    idx = json.loads((BASE / (WEIGHTS + ".index.json")).read_text())
    idx["metadata"]["total_size"] = sum(w.nbytes for w in weights.values())
    for f in [
        "LICENSE",
        "NOTICE",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
    ]:
        shutil.copyfile(BASE / f, SMALL / f)
    shutil.copyfile(BASE / "MANIFEST", SMALL / "UPSTREAM_MANIFEST")
    (SMALL / "CHANGES").write_text(
        "Converted lm_head from affine Q8 to Q4 in 128-value groups with MLX. See UPSTREAM_MANIFEST for original files.\n"
    )
    write(SMALL / "config.json", cfg)
    write(SMALL / (WEIGHTS + ".index.json"), idx)
    mx.save_safetensors(
        str(SMALL / "temp.safetensors"), weights, metadata={"format": "mlx"}
    )
    (SMALL / "temp.safetensors").replace(SMALL / WEIGHTS)
    info = {"bytes": (SMALL / WEIGHTS).stat().st_size, "sha256": sha(SMALL / WEIGHTS)}
    write(SMALL / "compression.json", info)
    print(info, flush=True)


def prefix(tokenizer, text, instruction=PROMPT, budget=LIMIT, context=512):
    if (
        not text.strip()
        or "<|" in text
        or any(k in text for k in ("<think>", "</think>"))
    ):
        raise ValueError("Empty or reserved prompt")
    s = (
        f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{text}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    tokens = tokenizer.encode(s, add_special_tokens=False)
    if len(tokens) + budget > context or tokens.count(166101) != 2:
        raise ValueError("Outside short dictation scope")
    return tokens


def tokenizer(root):
    """Read the pinned Llama BPE directly without asking Transformers to build an LM."""
    tok = LlamaTokenizer.from_pretrained(root, local_files_only=True)
    wrapper = TokenizerWrapper(tok, SPMStreamingDetokenizer)
    sample = "<|im_start|>user\nA vida é curta.<|im_end|>\n"
    if wrapper.encode(sample, add_special_tokens=False) != [
        166100,
        2714,
        13,
        152378,
        59321,
        5354,
        969,
        1366,
        152361,
        166101,
        13,
    ]:
        raise ValueError("Wrong BPE and control tokens")
    return wrapper


def open_model(profile):
    root, adapter = PROFILES[profile]
    if root == SMALL:
        verify(SMALL)
    if (
        adapter
        and sha(adapter / "adapter_config.json")
        != "b7d88395a0fc68d77a7722d024ba5ee69cb1adf2b2635546d2c011c91468e9ee"
    ):
        raise ValueError("Wrong LoRA settings")
    if adapter and sha(adapter / "adapters.safetensors") != DIGEST:
        raise ValueError("Wrong N1 adapter")
    m, config = load_model(root, trust_remote_code=False)
    if config.get("model_type") != "nanbeige" or config["num_hidden_layers"] != 22:
        raise ValueError("Incompatible Nanbeige weights")
    if adapter:
        m = load_adapters(m, str(adapter))
    m.eval()
    t = tokenizer(root)
    if t.eos_token_ids != {166101} or len(m.make_cache()) != 44:
        raise ValueError("Unexpected tokenizer or model")
    return m, t


def suggest(m, t, text):
    try:
        ids = prefix(t, text)
    except ValueError:
        return text
    pieces = []
    for token in stream_generate(m, t, ids, max_tokens=LIMIT):
        pieces.append(token.text)
        if token.finish_reason == "length":
            return text
    return "".join(pieces).strip() or text


def profile_run(profile, label=""):
    start = time.monotonic()
    m, t = open_model(profile)
    report = {
        "load_s": time.monotonic() - start,
        "bytes": (PROFILES[profile][0] / WEIGHTS).stat().st_size,
    }
    suggest(m, t, "Hello.")
    rows = read("test")
    ms = []
    serial = []
    for r in rows[:24]:
        start = time.monotonic()
        serial.append(suggest(m, t, r["input"]))
        ms.append(1000 * (time.monotonic() - start))
    report["serial_ms"] = {
        str(p): round(sorted(ms)[math.ceil(p * len(ms) / 100) - 1], 2)
        for p in (50, 95, 99)
    }
    report["times_ms"] = ms
    print(profile, report["serial_ms"], flush=True)
    for split in ["dev", "test"]:
        rows = read(split)
        prompts = [prefix(t, r["input"]) for r in rows]
        begin = time.monotonic()
        res = batch_generate(
            m,
            t,
            prompts,
            max_tokens=LIMIT,
            prefill_batch_size=4,
            completion_batch_size=10,
            return_token_ids=True,
        )
        pred = [s.strip() for s in res.texts]
        result = {
            "batch_s": time.monotonic() - begin,
            "overall": score(rows, pred),
            "cap": sum(len(ids) >= LIMIT for ids in res.token_ids),
        }
        safe = [
            r["input"] if len(ids) >= LIMIT or not d else d
            for ids, d, r in zip(res.token_ids, pred, rows, strict=True)
        ]
        result["cap_fallback"] = score(rows, safe)
        if split == "test":
            result["serial_disagreements"] = sum(
                a != b for a, b in zip(pred[:24], serial, strict=True)
            )
            result["fallback_disagreements"] = sum(
                a != b for a, b in zip(safe[:24], serial, strict=True)
            )
        for lang in sorted({r["lang"] for r in rows}):
            records = [
                (r, d) for r, d in zip(rows, pred, strict=True) if r["lang"] == lang
            ]
            result[lang] = score(*zip(*records, strict=True))
        write(
            OUT / f"{label}{profile}-{split}.json",
            [{"id": r["id"], "text": d} for r, d in zip(rows, pred, strict=True)],
        )
        if profile != "base":
            before = json.loads((OUT / f"base-{split}.json").read_text())
            if [x["id"] for x in before] != [r["id"] for r in rows]:
                raise ValueError("Misaligned paired evaluation")
            result["paired_vs_base"] = paired(rows, [x["text"] for x in before], pred)
        report[split] = result
        print(profile, split, result["overall"], flush=True)
    return report


def extended():
    """Use the validation minimum, with the same LoRA configuration as N1."""
    global DIGEST
    root = Path(".local/v2/trial2/artifacts")
    state = json.loads((root / "state.json").read_text())
    best = min(state["validation"], key=lambda r: r["loss"])
    if best != state["best"] or not state["complete"] or state["seen"] != 2997:
        raise ValueError("Incomplete N2")
    DIGEST = best["sha256"]
    for k in ["tuned", "compact"]:
        PROFILES[k] = (PROFILES[k][0], root / str(best["seen"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["compact", "bench", "suggest"])
    parser.add_argument("--profile", choices=PROFILES, default="tuned")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.extended:
        extended()
    if args.stage == "compact":
        compact()
        return
    verify()
    if args.stage == "bench":
        results = {}
        label = "n2-" if args.extended else ""
        for key in PROFILES:
            if args.extended and key == "base":
                continue
            results[key] = profile_run(key, label)
            write(OUT / f"{label}evaluation.json", results)
            gc.collect()
            mx.clear_cache()
        return
    m, t = open_model(args.profile)
    for line in sys.stdin:
        print(suggest(m, t, line.rstrip("\n")), flush=True)


if __name__ == "__main__":
    main()
