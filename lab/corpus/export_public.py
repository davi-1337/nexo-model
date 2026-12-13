"""Regenerate the two NexoCorpus v3 splits offline, using original scenario cards only."""

import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build
import sources

OUTPUT = sources.ROOT / ".local/v2/public/corpus"
CARDS_SHA = "0502853858b58fc1832d981a08d070c6331a04ddf92cf68ec13fdfd964eeb960"
# A new scenario or generator revision requires a fresh source and output review.
DIGESTS = {
    "train": "b7df26a5bd0a99c8ef63f5bb76b878e737c7856a9f76c43048a20edf64c22cf9",
    "dev": "ca3a6d0ea6b7adc224a7ef277a769c727ea38d670d57bd419f74fe67de521577",
}
# Synthetic times, money, percentages, file extensions and versions are expected.
# Scan all string values including nested negative examples, prefixes and repair cues.
BLOCK = re.compile(
    r"@|https?://|www\.|(?:/users/|/home/|[a-z]:\\)|"
    r"\b(?:cpf|cnpj|cep|ssn|password|senha|api[_ -]?key|my address|meu endereço)\b|"
    r"(?<!\d)(?:\d[\s().+-]*){7,}|\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"\b(?:rua|avenida)\s+\w+|\b\d+\s+\w+\s+(street|avenue|road)\b",
    re.IGNORECASE,
)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from strings(item)


def verify_row(row, split):
    source = "cards-" + split
    if (
        split not in DIGESTS
        or row["split"] != split
        or row["source"] != source
        or row["origin"] != "original-synthetic"
        or row["rights"] != "CC0-1.0"
        or row["consent"] != "synthetic, no participants"
        or row["persona"] is not None
        or row["audio"] is not None
        or row["revisions"] != []
        or row["id"] != source + "-" + row["source_id"]
        or row["family"] != row["group"]
        or not row["family"].startswith("card-")
    ):
        raise ValueError("Unexpected source, rights or participant metadata")
    if any(BLOCK.search(s) for s in strings(row)):
        raise ValueError("Potential identifier in a scenario")


def scenarios():
    sources.verify(build.CARDS, CARDS_SHA)
    groups = {}
    rows = {split: [] for split in DIGESTS}
    for seed in build.card_seeds():
        split = seed["split"]
        if split not in rows:
            continue
        if groups.setdefault(seed["family"], split) != split:
            raise ValueError("Scenario in more than one split")
        for row in build.variations(seed):
            verify_row(row, split)
            rows[split].append(row)
    for subset in rows.values():
        subset.sort(key=lambda r: build.order(r["id"]))
    return rows


def export(root=OUTPUT):
    rows = scenarios()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "v3"
    if dest.is_symlink():
        raise ValueError("Use a plain release directory")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "v3"
        stage.mkdir()
        sums = []
        for split, expected in DIGESTS.items():
            path = stage / (split + ".jsonl")
            build.lines(path, rows[split])
            sources.verify(path, expected)
            sums.append(f"{expected}  v3/{path.name}\n")
        (stage / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")
        if dest.exists():
            if sorted(p.name for p in dest.iterdir()) != sorted(
                p.name for p in stage.iterdir()
            ):
                raise ValueError("Unexpected release contents")
            for path in stage.iterdir():
                previous = dest / path.name
                if previous.is_symlink() or previous.read_bytes() != path.read_bytes():
                    raise ValueError("Different existing release")
        else:
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print((export() / "SHA256SUMS").read_text(), end="")
