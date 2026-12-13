"""Multilingual speech recognition on Apple Silicon, without automatic downloads."""
import argparse
import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import soundfile as sf
from mlx.utils import tree_flatten
from mlx_whisper.audio import log_mel_spectrogram
from mlx_whisper.load_models import load_model
from mlx_whisper.tokenizer import get_tokenizer

from fetch import DATA, check, sha


class LowRank(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        out_dim, in_dim = base.weight.shape
        scale = in_dim ** -0.5
        self.lora_a = mx.random.uniform(-scale, scale, (in_dim, rank))
        self.lora_b = mx.zeros((rank, out_dim))

    def __call__(self, x):
        y = self.base(x)
        return y + (2 * ((x @ self.lora_a) @ self.lora_b)).astype(y.dtype)


def flattened(model):
    return dict(tree_flatten(model.trainable_parameters()))


def digest(model, adapter):
    h = hashlib.sha256()
    for key, value in sorted(tree_flatten(model.parameters())):
        if (".lora_" in key) == adapter:
            h.update(key.encode())
            h.update(np.asarray(value).tobytes())
    return h.hexdigest()


def adapter_path():
    import json
    chosen = json.loads((DATA / "chosen.json").read_text())
    path = DATA / chosen["checkpoint"]
    if sha(path) != chosen["sha256"]:
        raise ValueError("Changed checkpoint")
    return path


def base(adapt=False, checkpoint=None):
    for name in ("weights/config.json", "weights/weights.npz"):
        check(name)
    folder = DATA / "weights"
    if (folder / "weights.safetensors").exists() or (folder / "model.safetensors").exists():
        raise ValueError("Unexpected alternate weight file")
    model = load_model(str(folder), mx.float16)
    model.freeze()
    if adapt or checkpoint:
        for block in model.decoder.blocks:
            for attention in [block.attn, block.cross_attn]:
                attention.query = LowRank(attention.query)
                attention.value = LowRank(attention.value)
        params = flattened(model)
        if len(params) != 32 or any(".lora_" not in k for k in params):
            raise ValueError("Unexpected trainable keys")
        if checkpoint:
            weights = mx.load(str(checkpoint))
            if set(weights) != set(params) or any(w.shape != params[k].shape for k,w in weights.items()):
                raise ValueError("Unexpected adapter layout")
            model.load_weights(list(weights.items()), strict=False)
        mx.eval(model.parameters())
    model.eval()
    return model


def mel(audio):
    if audio.ndim != 1 or not 0 < audio.size <= 480000 or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono recording of at most 30 s")
    return log_mel_spectrogram(audio, padding=480000-audio.size).astype(mx.float16)


def predict(model, audio, lang):
    result = model.decode(mel(audio), language=lang, without_timestamps=True,
                          temperature=0.0, sample_len=112)
    return result.text.strip()


def labels(utterances):
    items = []
    for row in utterances:
        tokenizer = get_tokenizer(True, language=row["language"])
        prefix = list(tokenizer.sot_sequence_including_notimestamps)
        # LibriSpeech is uppercase. Keep lexical punctuation such as apostrophes.
        text = row["text"].strip().lower()
        tokens = tokenizer.encode(" " + text[0].upper() + text[1:] + ".")
        items.append((prefix + tokens + [tokenizer.eot], len(prefix)))
    width = max(len(seq) for seq, _ in items)
    if width > 448:
        raise ValueError("Reference exceeds decoder capacity")
    ids = np.zeros((len(items), width), np.int32)
    mask = np.zeros_like(ids)
    for i, (seq, start) in enumerate(items):
        ids[i, :len(seq)] = seq
        mask[i, start:len(seq)] = 1
    return mx.array(ids[:, :-1]), mx.array(ids[:, 1:]), mx.array(mask[:, 1:])


def loss(model, features, x, y, weights):
    logits = model.decoder(x, features)[0].astype(mx.float32)
    nll = nn.losses.cross_entropy(logits, y)
    return (nll * weights).sum() / weights.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", choices=["pt", "en"])
    parser.add_argument("wav", type=Path)
    parser.add_argument("--untuned", action="store_true")
    args = parser.parse_args()
    recording, sr = sf.read(args.wav, dtype="float32")
    if sr != 16000:
        parser.error("Expected 16 kHz audio")
    recognizer = base(checkpoint=None if args.untuned else adapter_path())
    print(predict(recognizer, recording, args.lang))
