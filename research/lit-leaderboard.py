"""Read aggregate scores from the public Open ASR Leaderboard UI.

No authentication, model calls, submitted data, local files or third-party imports.
The live UI changes. Save the JSON output if an exact future comparison matters.
"""

import datetime
import hashlib
import json
import re
from html import unescape
from urllib.request import urlopen

URL = "https://hf-audio-open-asr-leaderboard.hf.space/config"


def clean(value):
    return unescape(re.sub(r"<[^>]+>", "", str(value))).strip()


def score(value):
    match = re.search(r"\d+(?:\.\d+)?", clean(value))
    return float(match[0]) if match else None


def read_tables(config):
    for component in config["components"]:
        if component["type"] != "dataframe":
            continue
        data = component["props"]["value"]
        if data and "headers" in data and "data" in data:
            yield data


if __name__ == "__main__":
    with urlopen(URL, timeout=30) as response:
        config = json.load(response)
    tables = list(read_tables(config))
    (english,) = (
        t for t in tables if "Rank Δ" in t["headers"] and "model" in t["headers"]
    )
    (multi,) = (t for t in tables if "Coverage" in t["headers"])
    (pt,) = (i for i, col in enumerate(multi["headers"]) if "Portuguese" in col)
    (en_score,) = (
        i for i, col in enumerate(english["headers"]) if col.startswith("Average WER")
    )
    en_name = english["headers"].index("model")
    multi_name = multi["headers"].index("Model")
    en_rows = [(clean(row[en_name]), score(row[en_score])) for row in english["data"]]
    multi_rows = [
        (
            clean(row[multi_name]),
            clean(row[multi["headers"].index("Coverage")]),
            score(row[pt]),
        )
        for row in multi["data"]
    ]
    pt_rows = sorted(
        [(name, value) for name, _, value in multi_rows if value is not None],
        key=lambda x: x[1],
    )
    if not en_rows or not pt_rows:
        raise RuntimeError("No scores. Inspect the public Space for schema changes.")
    digest = hashlib.sha256(
        json.dumps([en_rows, multi_rows], separators=(",", ":")).encode()
    ).hexdigest()
    print(
        json.dumps(
            {
                "retrieved_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "url": URL,
                "display_order_sha256": digest,
                "english_headers": english["headers"],
                "multilingual_headers": multi["headers"],
                "english_rows": len(en_rows),
                "multilingual_rows": len(multi_rows),
                "portuguese_scores": len(pt_rows),
                "english_first_five_name_and_wer": en_rows[:5],
                "multilingual_first_five_name_coverage_portuguese": multi_rows[:5],
                "lowest_five_displayed_portuguese": pt_rows[:5],
                "portuguese_comparators": [
                    item
                    for item in pt_rows
                    if re.search(
                        r"whisper|parakeet|qwen3|nemotron|transcribepsy|canary|voxtral|cohere|moonshine",
                        item[0],
                        re.IGNORECASE,
                    )
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
