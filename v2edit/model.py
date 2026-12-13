"""One encoder pass for every competing proposal in an utterance."""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .actions import choices, delta
from .base import BASE, verify

LEX = 512
DIM = 384
WIDTH = LEX + 3 * DIM
LIMIT = 512


class Ranker(nn.Module):
    def __init__(self, contextual):
        super().__init__()
        self.contextual = contextual
        self.layers = nn.Sequential(
            nn.Linear(WIDTH if contextual else LEX, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, x, mask):
        out = self.layers(x if self.contextual else x[..., :LEX]).squeeze(-1)
        # An absolute zero for the identity action makes abstention explicit.
        logits = torch.cat([torch.zeros_like(out[..., :1]), out[..., 1:]], dim=-1)
        return logits.masked_fill(~mask, -1e4)


class Encoder:
    def __init__(self, device="cpu"):
        from transformers import AutoModel, AutoTokenizer

        verify()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(
                BASE,
                local_files_only=True,
                reference_compile=False,
                weights_only=True,
                attn_implementation="eager",
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )

    @torch.no_grad()
    def states(self, texts):
        batch = self.tokenizer(
            texts,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=LIMIT + 1,
        )
        offsets = batch.pop("offset_mapping").tolist()
        lengths = batch.attention_mask.sum(-1).tolist()
        states = self.model(**batch.to(self.device)).last_hidden_state.cpu()
        return [
            (z[:n], o[:n]) if n <= LIMIT else None
            for z, o, n in zip(states, offsets, lengths, strict=True)
        ]


def vectors(opts, embedding):
    result = torch.zeros(len(opts), WIDTH)
    source = opts[0][1]
    for i, (_, draft, attrs) in enumerate(opts[1:], 1):
        for item in attrs:
            j = (
                int.from_bytes(
                    hashlib.blake2s(item.encode(), digest_size=4).digest(), "little"
                )
                % LEX
            )
            result[i, j] = 1
        if embedding is None:
            continue
        states, offsets = embedding
        a, b, _ = delta(source, draft)
        hits = [
            k
            for k, (start, end) in enumerate(offsets)
            if end > a and start < max(b, a + 1)
        ]
        if hits:
            first, last = hits[0], hits[-1]
            windows = (
                states[first : last + 1],
                states[max(0, first - 3) : first],
                states[last + 1 : last + 4],
            )
            for j, w in enumerate(windows):
                if len(w):
                    result[i, LEX + j * DIM : LEX + (j + 1) * DIM] = (
                        nn.functional.normalize(w.mean(0), dim=0) * 2
                    )
    return result


def prepare(texts, encoder, guard=True, veto=True):
    opts = [choices(s, guard, veto) for s in texts]
    active = sorted(
        (i for i, o in enumerate(opts) if len(o) > 1), key=lambda i: len(texts[i])
    )
    states = {}
    if encoder is not None:
        for start in range(0, len(active), 12):
            ids = active[start : start + 12]
            for i, value in zip(
                ids, encoder.states([texts[i] for i in ids]), strict=True
            ):
                if value is None:
                    opts[i] = opts[i][:1]
                else:
                    states[i] = value
    x = torch.zeros(len(opts), max(map(len, opts)), WIDTH)
    valid = torch.zeros(x.shape[:2], dtype=torch.bool)
    for i, o in enumerate(opts):
        x[i, : len(o)] = vectors(o, states.get(i))
        valid[i, : len(o)] = True
    return x, valid, opts


def select(prob, threshold):
    best, index = prob.max(-1)
    return torch.where(best >= threshold, index, 0).tolist()


class Editor:
    def __init__(self, folder, device="cpu"):
        import json

        from .base import sha

        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text())
        if sha(folder / "model.safetensors") != cfg["sha256"]:
            raise ValueError("Head checksum mismatch")
        self.model = Ranker(cfg["contextual"]).eval()
        self.model.load_state_dict(load_file(folder / "model.safetensors"))
        self.encoder = Encoder(device) if cfg["contextual"] else None
        self.threshold = cfg["threshold"]

    @torch.no_grad()
    def __call__(self, text):
        opts = choices(text)
        if len(opts) == 1:
            return text
        x, mask, groups = prepare([text], self.encoder)
        prob = self.model(x, mask).softmax(-1)
        return groups[0][select(prob, self.threshold)[0]][1]
