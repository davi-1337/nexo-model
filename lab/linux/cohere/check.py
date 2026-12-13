"""CPU check using only public local S3 assets and a random tiny model."""

import json
import tempfile
from pathlib import Path

import torch
import train as t
from transformers import CohereAsrV2Config

ROOT = Path(__file__).resolve().parents[3] / ".local/v2"
LARGE = ROOT / "large"


def verify_layout():
    # Allocate no native 2B weights. Drop MLX quantization metadata only.
    settings = json.loads((LARGE / "base/config.json").read_text())
    for name in ("quantization", "quantization_config"):
        settings.pop(name)
    config = CohereAsrV2Config.from_dict(settings)
    with torch.device("meta"):
        native = t.attach(t.CohereAsrV2ForConditionalGeneration(config))
    reference = t.load_file(str(LARGE / "64/adapter.safetensors"))
    if (
        len(native) != 32
        or sum(p.numel() for p in native.values()) != 131072
        or native.keys() != reference.keys()
        or any(
            p.shape != reference[k].shape or p.dtype != reference[k].dtype
            for k, p in native.items()
        )
    ):
        raise ValueError("Adapter layout differs from S3")
    print("Matched 32 tensors and 131072 FP32 parameters")


def inputs(tmp):
    order = [
        json.loads(x)["id"]
        for x in (LARGE / "train-ids.jsonl").read_text().splitlines()
    ]
    pool = {
        r["id"]: r
        for r in map(
            json.loads, (ROOT / "speech/manifest.jsonl").read_text().splitlines()
        )
    }
    rows = [pool[i] for i in order]
    manifest = tmp / "train.jsonl"
    bad = [dict(rows[0], split="dev"), *rows[1:]]
    manifest.write_text("\n".join(map(json.dumps, bad)))
    try:
        t.read_rows(manifest)
    except ValueError:
        pass
    else:
        raise RuntimeError("Incorrectly accepted development data")
    manifest.write_text("\n".join(map(json.dumps, rows)))
    selected = t.read_rows(manifest)
    for row in selected:
        row["location"] = ROOT / "speech" / row["location"].relative_to(tmp.resolve())
    return selected


def verify_step(tmp):
    rows = inputs(tmp)
    tok = t.Tokenizer.from_file(str(LARGE / "base/tokenizer.json"))
    extractor = t.CohereAsrFeatureExtractor(
        **json.loads((LARGE / "base/processor_config.json").read_text())[
            "feature_extractor"
        ]
    )
    extractor.dither = 0.0
    config = CohereAsrV2Config(
        encoder_config={
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "subsampling_conv_channels": 8,
        },
        decoder_config={
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "head_dim": 8,
        },
        alignment_head_config={
            "word_timestamp_layer": 0,
            "word_boundary_layer": 1,
            "vocab_size": 64,
            "hidden_size": 32,
        },
    )
    cls = t.CohereAsrV2ForConditionalGeneration
    cls(config).save_pretrained(tmp / "tiny")
    model = cls.from_pretrained(
        str(tmp / "tiny"),
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
    ).eval()
    x, y, _ = t.batch(rows[:4], extractor, tok, config, "cpu", torch.bfloat16)
    if not (y[:, :5] == -100).all() or (y[:, 5] == -100).any():
        raise ValueError("Decoder prompt mask")
    if not (y == config.eos_token_id).sum(1).eq(1).all():
        raise ValueError("EOS mask")
    base = t.loss(model, x, y).item()
    frozen = [(p, p._version) for p in model.parameters()]
    params = t.attach(model)
    opt = torch.optim.Adam(params.values(), lr=t.LR)
    value, grad = t.step(model, opt, params, x, y)
    if value != base or any(p._version != v for p, v in frozen):
        raise ValueError("Unexpected change to base")
    if not any(
        p.count_nonzero() for name, p in params.items() if name.endswith("lora_b")
    ):
        raise ValueError("Adapter failed to update")
    print("First training loss", value, "gradient", grad)
    print("Verified export", t.save(tmp / "adapter.safetensors", params))
    for i in range(4, len(rows), 4):
        t.batch(rows[i : i + 4], extractor, tok, config, "cpu", torch.float32)
    print("Validated 64 training batches")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(t.SEED)
    verify_layout()
    with tempfile.TemporaryDirectory() as d:
        verify_step(Path(d))
