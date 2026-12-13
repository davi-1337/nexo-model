"""Compare the isolated CPU test fixture against the native mlx-lm code."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.nanbeige import Model, ModelArgs
from mlx_lm.tuner.utils import load_adapters


def check(root):
    mx.set_default_device(mx.cpu)
    model = Model(ModelArgs.from_dict(json.loads((root / "config.json").read_text())))
    model.load_weights(str(root / "base.safetensors"))
    model.eval()
    ref = mx.load(str(root / "outputs.safetensors"))
    inputs = ref["ids"].astype(mx.int32)
    original = model(inputs)
    mx.eval(original)
    load_adapters(model, str(root))
    actual = model(inputs)
    error = mx.max(mx.abs(actual - ref["logits"])).item()
    change = mx.max(mx.abs(actual - original)).item()
    print(
        "MLX maximum absolute logit error", error, "maximum change from adapter", change
    )
    if not (error < 2e-5 and change > 1e-4):
        raise ValueError("Incompatible adapter")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
