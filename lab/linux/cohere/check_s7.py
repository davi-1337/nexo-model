"""Check S7 batching, student updates, packed audio and frontend parity on CPU."""

import json
from pathlib import Path

import train_s7 as a
from train import np, torch
from transformers import CohereAsrV2Config

t = a.t
ROOT = Path(__file__).resolve().parents[3] / ".local/v2"


def main():
    torch.set_num_threads(2)
    torch.manual_seed(a.SEED)
    folder = ROOT / "large/base"
    tok = t.Tokenizer.from_file(str(folder / "tokenizer.json"))
    fe = t.CohereAsrFeatureExtractor(
        **json.loads((folder / "processor_config.json").read_text())[
            "feature_extractor"
        ]
    )
    fe.dither = 0.0
    rows = t.read_rows(ROOT / "asrprep/train.jsonl")
    for row in rows:
        row["samples"] = len(t.sound(row))
    for width in (2, 4, 8):
        blocks = a.layout(rows, 8, width)
        assigned = [
            [r for b in blocks for p in b[i::width] for r in p] for i in range(width)
        ]
        assert all(len(g) == len(rows) // width for g in assigned)
        assert {r["id"] for g in assigned for r in g} == {r["id"] for r in rows}
    rows = rows[:4]
    x = [t.sound(r) for r in rows]
    audio = np.concatenate([(w * 32768).astype("<i2") for w in x])
    start = 0
    for r, w in zip(rows, x, strict=True):
        r.update(offset=start, samples=len(w), sha256=r["pcm_sha256"])
        start += len(w)
    waves = a.samples(rows, audio)
    clean, mixed, mask = a.features(waves, fe, "cpu", 0)
    native = fe(x, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    assert torch.equal(mask, native.attention_mask)
    assert torch.equal(clean, native.input_features.bfloat16())
    assert torch.equal(clean[0], mixed[0]) and not torch.equal(clean[1:], mixed[1:])
    try:
        a.samples(rows, audio + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted corrupt PCM")
    cfg = CohereAsrV2Config(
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
    model = t.CohereAsrV2ForConditionalGeneration(cfg).to(dtype=torch.bfloat16).eval()
    frozen = [(p, p._version) for p in model.parameters()]
    switches, params = a.s.attach(model)
    opt = torch.optim.AdamW(params.values(), lr=a.LR)
    for step in (1, 2):
        data = a.batch(rows, waves, fe, tok, cfg, "cpu", step)
        stats = a.update(model, switches, opt, params, *data, 1)
        assert stats["tokens"] > 0 and stats["norm"] > 0
    assert all(p._version == v and p.grad is None for p, v in frozen)
    assert any(p.count_nonzero() for k, p in params.items() if k.endswith("lora_b"))
    print(
        "Verified masks, features, PCM integrity, balanced assignment, updates and frozen base."
    )


if __name__ == "__main__":
    main()
