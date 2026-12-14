"""Exercise two S5 updates and export on a CPU model with real training audio."""

import json
import tempfile
from pathlib import Path

from train_s5 import LR, MANIFEST, SEED, TRAIN, anchor, attach, prepare, step, t, torch
from transformers import CohereAsrV2Config

V2 = Path(__file__).resolve().parents[3] / ".local/v2"


def run():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    manifest = V2 / "asrprep/train.jsonl"
    assert t.sha(manifest) == MANIFEST and t.sha(Path(t.__file__)) == TRAIN
    rows = t.read_rows(manifest)
    assert all(r["license"] == "CC-BY-4.0" for r in rows)
    assert sum(len(t.sound(r)) for r in rows) == 56761761
    folder = V2 / "large/base"
    tok = t.Tokenizer.from_file(str(folder / "tokenizer.json"))
    fe = t.CohereAsrFeatureExtractor(
        **json.loads((folder / "processor_config.json").read_text())[
            "feature_extractor"
        ]
    )
    fe.dither = 0.0
    conf = CohereAsrV2Config(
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
    model = t.CohereAsrV2ForConditionalGeneration(conf).to(dtype=torch.bfloat16).eval()
    original = [(p, p._version) for p in model.parameters()]
    switches, params = attach(model)
    opt = torch.optim.Adam(params.values(), lr=LR)
    clean, noisy, target, _ = prepare(rows[:4], fe, tok, conf, "cpu", torch.bfloat16, 0)
    ref = anchor(model, switches, clean)
    assert not torch.equal(noisy["input_features"], clean["input_features"])
    assert (target[:, :5] == -100).all()
    for i in range(2):
        stats = step(model, switches, opt, params, clean, noisy, target)
        print(stats, flush=True)
        assert all(p._version == v and p.grad is None for p, v in original)
        assert torch.equal(anchor(model, switches, clean), ref)
        assert all(m.enabled for m in switches)
    assert any(p.count_nonzero() for k, p in params.items() if k.endswith("lora_b"))
    # The random teacher may agree with no real reference tokens. Exercise the
    # positive branch with artificial labels while holding its input fixed.
    forced = torch.where(target == -100, target, ref.argmax(-1))
    forced[:, -1] = -100
    expected = (
        (forced != -100)
        & forced.ne(conf.eos_token_id)
        & ((forced != -100).long().cumsum(1) > 1)
    )
    stats = step(model, switches, opt, params, clean, noisy, forced)
    assert stats["confirmed"] == expected.sum().item() > 0
    assert stats["confirmed_ce"] > 0
    assert torch.equal(anchor(model, switches, clean), ref)
    print("Checked synthetic agreement mask", stats["confirmed"])
    with tempfile.TemporaryDirectory() as d:
        print(
            "Verified exported adapter", t.save(Path(d) / "adapter.safetensors", params)
        )


if __name__ == "__main__":
    run()
