"""Offline structural checks. The final test replays the hash-pinned builder."""

import importlib.util
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("contrast_data", HERE / "build.py")
b = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(b)

EXPECTED = {
    "train.jsonl": "5df69527124f4010375777e9193dd72f7f32e64fef8681bc8568c2397aa1d36b",
    "dev.jsonl": "3cdf2ef314569cd5c04e451d10d66bc39b3ea9ee29579dd0e91031d388ba5fda",
    "public/data/train.jsonl": "a31392db8c1403dbd88081253ed622aeeae9a6d7a82dd52ea01c4e9e9b20a692",
    "public/data/validation.jsonl": "3830203ad90d165e85831812b647562a36373c677dbbedfd7dc0579449b4e643",
}


class TextData(unittest.TestCase):
    def test_family_integrity(self):
        pairs = list(b.original())
        self.assertEqual(Counter(p for p, r in pairs), {"train": 956, "dev": 124})
        self.assertEqual(len({r["id"] for p, r in pairs}), 1080)
        self.assertEqual(len({r["input"] for p, r in pairs}), 1080)
        groups = {s: {r["group"] for p, r in pairs if p == s} for s in ("train", "dev")}
        self.assertFalse(groups["train"] & groups["dev"])
        self.assertEqual((len(groups["train"]), len(groups["dev"])), (71, 10))
        for _, r in pairs:
            self.assertEqual(r["source"], b.KEY)
            self.assertTrue(r["language"] in b.LANGS)
            self.assertTrue(r["input"].strip() and r["target"].strip())
            self.assertNotIn("<|", r["input"] + r["target"])

    def test_edit_controls_are_aligned(self):
        frames = defaultdict(dict)
        for _, r in b.original():
            if r["category"] == "inline":
                self.assertNotEqual(r["input"], r["target"])
            if r["category"] in (
                "history",
                "alternative",
                "clean",
                "literal",
                "emphasis",
            ):
                self.assertEqual(r["input"], r["target"])
            frames[(r["group"], r["language"])][r["category"]] = r
        patterned = [frame for frame in frames.values() if "inline" in frame]
        self.assertEqual(len(patterned), 54 * 3)
        for frame in patterned:
            self.assertEqual(len(frame), 6)
            self.assertEqual(frame["inline"]["target"], frame["clean"]["input"])
            self.assertEqual(
                frame["restart"]["target"], frame["retrospective"]["target"]
            )
            self.assertNotEqual(
                frame["inline"]["target"], frame["retrospective"]["target"]
            )

    def test_development_guard(self):
        phrase = (
            "As sete caixas chegaram com o lacre amarelo e as outras três ainda não."
        )
        holdout = [{"input": phrase, "target": "guarde o inventário impresso"}]
        guard = b.Reserved(holdout)
        self.assertEqual(guard.match(holdout[0]), "raw-input")
        self.assertEqual(
            guard.match({"input": "Guarde o inventário impresso!", "target": ""}),
            "normalized",
        )
        self.assertEqual(
            guard.match({"input": "Amanhã. " + phrase, "target": ""}), "span"
        )
        self.assertEqual(
            guard.match({"input": "guarde o inventário impressos", "target": ""}),
            "near",
        )
        self.assertIsNone(guard.match({"input": "?", "target": ""}))
        self.assertIsNone(
            guard.match({"input": "O moinho fechou no sábado.", "target": ""})
        )

    def test_verify_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            location = Path(tmp)
            cached = location / "sources/bad.jsonl"
            cached.parent.mkdir()
            cached.write_text("broken")
            with self.assertRaisesRegex(ValueError, "Missing or invalid"):
                b.resolve("bad.jsonl", ("unused", "0" * 64, "unused"), location, False)

    def test_frozen_build(self):
        specs = dict(b.UPSTREAM, tokenizer=b.TOK)
        if any(
            not (b.ROOT / spec[2]).exists()
            and not (
                b.DEST
                / "sources"
                / (key + (".json" if key == "tokenizer" else ".jsonl"))
            ).exists()
            for key, spec in specs.items()
        ):
            self.skipTest("Run build.py --fetch to cache pinned sources")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if (b.DEST / "sources").is_dir():
                (root / "sources").symlink_to(
                    b.DEST / "sources", target_is_directory=True
                )
            report = b.prepare(root)
            self.assertEqual(
                report["splits"]["train"]["intent"],
                {"keep": 2143, "edit": 2973, "empty": 20},
            )
            self.assertEqual(
                report["splits"]["dev"]["intent"],
                {"keep": 208, "edit": 255, "empty": 1},
            )
            self.assertEqual(
                report["exclusions"]["dictation-cleanup/empty-identity"], 1
            )
            for name, digest in EXPECTED.items():
                self.assertEqual(b.digest(root / name), digest)
            train, dev = [
                list(map(json.loads, (root / x).read_text().splitlines()))
                for x in ("train.jsonl", "dev.jsonl")
            ]
            self.assertEqual(len({r["input"] for r in train + dev}), 5600)
            self.assertFalse(any(r["input"] == r["target"] == "" for r in train + dev))
            self.assertEqual(
                {
                    r["group"].split("/")[1]
                    for r in dev
                    if r["source"] == "dictation-cleanup"
                },
                set(b.DEV_PERSONAS),
            )
            self.assertFalse({r["group"] for r in train} & {r["group"] for r in dev})
            for source, filename in [(train, "train"), (dev, "validation")]:
                public = list(
                    map(
                        json.loads,
                        (root / f"public/data/{filename}.jsonl")
                        .read_text()
                        .splitlines(),
                    )
                )
                self.assertEqual([r for r in source if r["source"] == b.KEY], public)


if __name__ == "__main__":
    unittest.main()
