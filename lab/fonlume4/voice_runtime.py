"""Local MLX loader. The caller verifies the pinned base and adapter files."""

import os
import re

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")


def load_voice(base, adapter=None, strength=1.0):
    import mlx.core as mx
    from mlx import nn
    from mlx_audio.stt import load

    class Full(nn.Module):
        def __init__(self, projection, delta):
            super().__init__()
            self.projection = projection
            self.delta = delta

        def __call__(self, x):
            raw = self.projection(x)
            addition = x @ self.delta.T
            return raw + (strength * addition).astype(raw.dtype)

    class Residual(nn.Module):
        def __init__(self, projection, a, b):
            super().__init__()
            self.projection = projection
            self.a, self.b = a, b

        def __call__(self, x):
            raw = self.projection(x)
            return raw + (2 * strength * ((x @ self.a) @ self.b)).astype(raw.dtype)

    model = load(str(base))
    model._frontend.config.dither = 0.0
    model.eval()
    model.freeze()
    if adapter is not None:
        state = mx.load(str(adapter))
        layers = model.model["decoder"].layers
        used = set()
        if any(k.endswith(".delta") for k in state):
            expected = {
                f"model.decoder.layers.{i}.encoder_attn.{proj}_proj.delta"
                for i in range(8)
                for proj in ("q", "v")
            }
            if state.keys() != expected:
                raise ValueError("Missing or extra dense speech projections")
            for key in sorted(expected):
                _, _, _, i, _, attr, _ = key.split(".")
                attn = layers[int(i)].encoder_attn
                projection = getattr(attn, attr)
                delta = state[key]
                if (
                    delta.shape != (1024, 1024)
                    or delta.dtype != mx.bfloat16
                    or not mx.all(mx.isfinite(delta)).item()
                ):
                    raise ValueError("Invalid dense speech adapter layout")
                setattr(attn, attr, Full(projection, delta))
                used.add(key)
        for name in sorted(k for k in state if k.endswith(".lora_a")):
            match = re.fullmatch(
                r"model\.decoder\.layers\.(\d+)\.(encoder_attn|self_attn)\.([qkvo]_proj)\.lora_a",
                name,
            )
            if match is None:
                raise ValueError("Unexpected speech adapter key")
            i, kind, target = match.groups()
            attn = getattr(layers[int(i)], kind)
            linear = getattr(attn, target)
            other = name[:-1] + "b"
            a, b = state[name], state[other]
            out_size, packed = linear.weight.shape
            if (
                a.shape[0] * linear.bits != packed * 32
                or b.shape != (a.shape[1], out_size)
                or a.shape[1] not in (4, 8, 16)
                or not mx.all(mx.isfinite(a)).item()
                or not mx.all(mx.isfinite(b)).item()
            ):
                raise ValueError("Invalid speech adapter layout")
            setattr(attn, target, Residual(linear, a, b))
            used.update([name, other])
        if not used or used != state.keys():
            raise ValueError("Unexpected adapter factors")
    mx.eval(model.parameters())
    return model


def transcribe(model, wave, language="auto"):
    import numpy as np

    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Expected finite mono audio")
    if np.max(np.abs(wave), initial=0.0) <= 1 / 32768:
        return ""
    return model.generate(
        wave, language=language, transcript_mode="verbatim", max_tokens=192
    ).text.strip()
