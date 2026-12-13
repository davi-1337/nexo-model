"""Read-only tests for a frozen export. Only aggregate test-set data are printed."""

import json
import re
import sys
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build
import sources

MANIFEST_SHA = "9daf9c99a8f285b117adba32bdd0df1951c3fe41e7dee9392c29ac13268699b8"


def replay_repair(row):
    """Reconstruct without consulting the card generator."""
    text = row["input"]
    for link in row["repairs"]:
        old, cue, new = (re.escape(link[k]) for k in ("old", "cue", "replacement"))
        pattern = rf"{old},? {cue},? {new}"
        text, n = re.subn(
            pattern, lambda _m, value=link["replacement"]: value, text, count=1
        )
        if n != 1:
            raise ValueError(row["id"])
    return text.rstrip(".?")


class GuardTests(unittest.TestCase):
    def test_normalizes_whitespace_diacritics_and_casing(self):
        g = build.Guard()
        g.add(["Onde está o cartão?"])
        self.assertEqual(g.hit([" ONDE\testá o cartao."]), "exact")
        self.assertIsNone(g.hit(["O arquivo abre na janela."]))

    def test_near_and_partial_overlap(self):
        g = build.Guard()
        g.add(["No caminho eu vi dois cachorros brincando ao lado da escola."])
        self.assertEqual(
            g.hit(["No caminho eu vi três cachorros brincando ao lado da escola."]),
            "near",
        )
        self.assertEqual(
            g.hit(
                [
                    "Antes de chegar, no caminho eu vi dois cachorros brincando ao lado da padaria no fim da rua."
                ]
            ),
            "span",
        )

    def test_checksum_fails_closed(self):
        with TemporaryDirectory(dir=sources.OUT) as folder:
            tmp = Path(folder) / "data"
            tmp.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                sources.verify(tmp, "0" * 64)


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sources.prepare()
        mf = sources.OUT / "manifest.json"
        sources.verify(mf, MANIFEST_SHA)
        cls.manifest = json.loads(mf.read_text())
        cls.rows = {}
        for name in build.FILES:
            p = sources.OUT / (name + ".jsonl")
            sources.verify(p, cls.manifest["files"][name]["sha256"])
            cls.rows[name] = [json.loads(line) for line in p.read_text().splitlines()]

    def test_provenance_and_lengths(self):
        ids = set()
        for filename, want in self.manifest["recipes"].items():
            p = sources.HERE / filename
            sources.verify(p if p.exists() else sources.ROOT / filename, want)
        for name, subset in self.rows.items():
            stats = self.manifest["files"][name]
            self.assertEqual(len(subset), stats["rows"])
            self.assertEqual(Counter(x["lang"] for x in subset), stats["languages"])
            self.assertEqual(
                len({build.normalize(r["input"]) for r in subset}), len(subset)
            )
            for row in subset:
                self.assertNotIn(row["id"], ids)
                ids.add(row["id"])
                self.assertEqual(row["split"], name)
                self.assertEqual(
                    row["rights"],
                    "CC0-1.0" if row["source"].startswith("cards-") else "CC-BY-4.0",
                )
                self.assertIn(row["lang"], ("pt", "en", "mixed"))
                self.assertTrue(row["input"].strip() and row["target"].strip())
                self.assertEqual(row["input"], row["verbatim"])
                self.assertEqual([row["target"]], row["alternatives"])
                self.assertEqual(row["is_copy"], row["input"] == row["target"])
                self.assertTrue(
                    row["review_required"] == (row["category"] == "ambiguous")
                )
                self.assertFalse(row["review_required"] and not row["is_copy"])
                self.assertFalse(row["revisions"] or row["audio"])
                self.assertNotIn(row["target"], row["negatives"])
        for source, c in self.manifest["filters"].items():
            if "raw" in c:
                self.assertEqual(2 * c["raw"], sum(c.values()), source)
            count = sum(
                row["source"] == source for rows in self.rows.values() for row in rows
            )
            self.assertEqual(c["emitted"], count)

    def test_spans_and_prefixes(self):
        for subset in self.rows.values():
            for r in subset:
                i = 0
                for span in r["spans"]:
                    self.assertEqual(span["start"], i)
                    self.assertGreater(span["end"], i)
                    i = span["end"]
                self.assertEqual(i, len(r["input"]))
                if r["lang"] == "mixed":
                    self.assertEqual(
                        {s["language"] for s in r["spans"]}, {"pt-BR", "en"}
                    )
                for p in r["prefixes"][:-1]:
                    self.assertTrue(r["input"].startswith(p["input"]))
                    self.assertEqual(p["input"], p["target"])
                self.assertEqual(
                    r["prefixes"][-1], {"input": r["input"], "target": r["target"]}
                )

    def test_repair_evidence_and_protected_tokens(self):
        for subset in self.rows.values():
            for r in subset:
                op = r["category"]
                if op in {"repair", "multiple"}:
                    self.assertEqual(len(r["repairs"]), 2 if op == "multiple" else 1)
                    self.assertEqual(
                        replay_repair(r), r["target"].rstrip(".?"), r["id"]
                    )
                    if op == "repair":
                        self.assertEqual(len(r["negatives"]), 1)
                if op in {"hesitation", "restart", "punctuation"}:
                    # Edits in these classes may remove tokens but never invent any.
                    it = iter(build.normalize(r["input"]).split())
                    self.assertTrue(
                        all(w in it for w in build.normalize(r["target"]).split()),
                        r["id"],
                    )
                    numbers = r"\d+(?:[.,:]\d+)?"
                    self.assertEqual(
                        re.findall(numbers, r["input"]),
                        re.findall(numbers, r["target"]),
                        r["id"],
                    )
                if op == "fragment":
                    self.assertTrue(r["target"].endswith("…"))

    def test_independent_partitions(self):
        for left, right in combinations(self.rows, 2):
            a, b = self.rows[left], self.rows[right]
            for field in ("family", "persona", "source"):
                la = {x[field] for x in a if x[field]}
                lb = {x[field] for x in b if x[field]}
                self.assertFalse(la & lb)
            la = {build.normalize(r[k]) for r in a for k in ("input", "target")}
            lb = {build.normalize(r[k]) for r in b for k in ("input", "target")}
            self.assertFalse(la & lb)
            self.assertFalse(
                set().union(*(set(build.Guard.grams(t)) for t in la))
                & set().union(*(set(build.Guard.grams(t)) for t in lb))
            )
            # Check every length, independently of the builder's length buckets.
            ordered = sorted(lb)
            worst = max(
                process.extractOne(t, ordered, scorer=fuzz.ratio)[1] for t in la
            )
            self.assertLess(worst, build.NEAR)
            print(f"{left} / {right}  {worst:.2f}", flush=True)

    def test_external_quarantine(self):
        guard, n = build.benchmark()
        self.assertEqual(n, self.manifest["quarantine"])
        for subset in self.rows.values():
            for row in subset:
                self.assertIsNone(guard.hit([row["input"], row["target"]]), row["id"])

    def test_author_sources_and_previous_validation(self):
        history = {r["id"]: r for r in sources.records("barali-train.jsonl")}
        official = {r["persona"] for r in sources.records("barali-heldout.jsonl")}
        old = {i for i, r in history.items() if int(r["persona"][1:]) % 5 == 0}
        self.assertEqual(len(old), 623)
        self.assertEqual(
            set(json.loads((sources.OUT / "barali-dev-ids.json").read_text())), old
        )
        guarded = build.Guard()
        for rid in sorted(old):
            guarded.add([history[rid]["input"], history[rid]["output"]])
        for split, subset in self.rows.items():
            for row in subset:
                if split in ("barali-aux", "train"):
                    self.assertIsNone(
                        guarded.hit([row["input"], row["target"]]), row["id"]
                    )
                if row["persona"]:
                    idx = row["source_id"]
                    self.assertEqual(row["input"], history[idx]["input"])
                    self.assertEqual(row["target"], history[idx]["output"])
                    self.assertEqual(idx in old, split == "barali-dev")
                    self.assertEqual(row["persona"] in official, split != "train")

    def test_upstream_training_reference(self):
        prompts = {n: dict(sources.fleurs(n, "train")) for n in ("pt_br", "en_us")}
        collector = {
            r["text_id"]: r["text"]
            for r in sources.records("sem-train.jsonl")
            if r["origin"] == "common_voice:sentence-collector"
            and r["split"] == "train"
        }
        selected = set()
        for row in self.rows["train"]:
            origin = row["source"]
            rid = row["source_id"]
            if origin == "semfence":
                self.assertEqual(row["target"], collector[rid])
            elif origin.startswith("fleurs-"):
                self.assertEqual(row["target"], prompts[origin[7:]][rid])
                self.assertEqual(row["family"], "fleurs-" + rid)
            else:
                continue
            selected.add(origin + "-" + rid)
        self.assertEqual(
            selected, set((sources.HERE / "approved.txt").read_text().splitlines())
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
