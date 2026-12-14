"""Integrity tests use generated tones and fabricated labels, never human recordings."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pack
import soundfile as sf
from curate import Block, canonical, choose, fingerprint


def wav(signal):
    buf = io.BytesIO()
    sf.write(buf, signal, pack.RATE, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def tone(freq):
    t = np.arange(3 * pack.RATE) / pack.RATE
    return (
        0.12 * np.sin(2 * np.pi * freq * t) * (0.55 + 0.4 * np.sin(2 * np.pi * 2.3 * t))
    ).astype(np.float32)


class VoiceDataTests(unittest.TestCase):
    def test_guard_matches_punctuation_accent_near_text_and_level(self):
        b = Block()
        text = "São quatro pessoas no grupo de leitura da próxima semana."
        b.ban_text(text)
        self.assertEqual(
            b.text_conflict(
                "SAO quatro pessoas no grupo de leitura da proxima semana!"
            ),
            "duplicate_text",
        )
        self.assertEqual(
            b.text_conflict("São quatro pessoas no grupo de leitura da próxima terça."),
            "similar_text",
        )
        self.assertIsNone(b.text_conflict("I can hear the doorbell ringing."))
        self.assertEqual(canonical("ABC-123"), "abc 123")
        a = (32768 * tone(440)).astype("<i2")
        b.ban_pcm("a", fingerprint(a.tobytes()))
        self.assertEqual(
            b.audio_conflict("b", fingerprint((a // 2).tobytes())), "similar_envelope"
        )
        self.assertEqual(b.audio_conflict("a", 0), "duplicate_pcm")

    def test_signal_filters(self):
        r = {"normalized": "one two three four five", "duration": 3}
        x = tone(330)
        pcm, reason = pack.convert(wav(x), r)
        self.assertIsNone(reason)
        self.assertEqual(len(pcm), 6 * pack.RATE)
        self.assertEqual(pack.convert(wav(x * 0), r)[1], "quiet")
        self.assertEqual(pack.convert(wav(np.sign(x)), r)[1], "clipping")
        self.assertEqual(pack.convert(wav(x[:1000]), r)[1], "duration")
        self.assertEqual(pack.convert(wav(x), dict(r, normalized="hi"))[1], "density")
        self.assertEqual(
            pack.convert(wav(np.where(np.arange(len(x)) < 3000, x, 0)), r)[1], "sparse"
        )
        with self.assertRaises(ValueError):
            pack.convert(wav(np.stack([x, x], axis=1)), r)

    def test_no_prompt_leak_across_languages(self):
        rng = np.random.default_rng(13)
        rows = []
        for lang in ("pt", "en"):
            for i, s in enumerate(
                [
                    "red flower",
                    "green car",
                    "yellow umbrella",
                    "purple book",
                    "blue shoes",
                ]
            ):
                rows.append(
                    {
                        "normalized": lang + " " + s,
                        "source": "fleurs",
                        "language": lang,
                        "group": str(i),
                        "asset": lang,
                        "row": i,
                        "sha256": lang + str(i),
                        "fp": int.from_bytes(rng.bytes(16), "big"),
                    }
                )
        chosen, _ = choose(rows, Block(), 2, 2)
        dev = {r["group"] for r in chosen if r["split"] == "dev"}
        train = {r["group"] for r in chosen if r["split"] == "train"}
        self.assertEqual(len(dev), 2)
        self.assertFalse(train & dev)

    def test_full_ledger_has_only_training_assets(self):
        summary = json.loads((pack.HERE / "summary.json").read_text())
        self.assertEqual(pack.checksum(pack.INDEX), summary["sha256"]["ledger"])
        self.assertEqual(
            pack.checksum(pack.HERE / "sources.json"), summary["sha256"]["sources"]
        )
        rows = list(pack.load(pack.INDEX))
        self.assertEqual(
            {r["asset"] for r in rows},
            {k for k in pack.FILES if not k.endswith(".tsv")},
        )
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({r["sha256"] for r in rows}), len(rows))
        self.assertEqual(len({r["text_sha256"] for r in rows}), len(rows))
        for row in rows:
            self.assertRegex(pack.FILES[row["asset"]]["path"], r"/train[.-]")
            self.assertEqual(
                set(row),
                {
                    "id",
                    "asset",
                    "row",
                    "source",
                    "language",
                    "locale",
                    "samples",
                    "sha256",
                    "text_sha256",
                    "split",
                },
            )

    def test_lossless_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            index = out / "tiny.jsonl"
            entries = []
            audio = bytearray()
            for i, split in enumerate(pack.SPLITS):
                r = {
                    "asset": "pt_br.tar.gz",
                    "row": i,
                    "language": "pt",
                    "locale": "pt_br",
                    "source": "fleurs",
                    "normalized": ["Som de teste um.", "Outra frase de teste."][i],
                    "split": split,
                    "duration": 3,
                }
                pcm, _ = pack.convert(wav(tone(440 + 220 * i)), r)
                lock = pack.ledger(r, pcm)
                entries.append(lock)
                pack.dump(
                    out / f"{split}.jsonl",
                    [dict(lock, normalized=r["normalized"], offset=len(audio) // 2)],
                )
                audio.extend(pcm)
            pack.dump(index, entries)
            path = out / "audio.pcm"
            path.write_bytes(audio)
            with patch.object(pack, "INDEX", index):
                pack.verify(out)
                pack.flac(out, False)
                path.unlink()
                pack.flac(out, True)
                self.assertEqual(path.read_bytes(), audio)
                audio[2] ^= 1
                path.write_bytes(audio)
                with self.assertRaisesRegex(ValueError, "lock"):
                    pack.verify(out)


if __name__ == "__main__":
    unittest.main()
