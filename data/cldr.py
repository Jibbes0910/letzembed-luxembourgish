"""Measure four-language CLDR alignment coverage without redistributing source text."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from letzembed import Encoder
from letzembed.resources import ensure
from training.prepare import prepare

REVISION = "72ac80309c11b63a0a67f64211ac10274fa49bf7"
ROOT = f"https://raw.githubusercontent.com/unicode-org/cldr-json/{REVISION}/cldr-json/"
LANGS = ("lb", "de", "fr", "en")
FILES = json.loads(
    Path(__file__).with_name("cldr-sha256.json").read_text(encoding="utf-8")
)


def normalize(text):
    return re.sub(
        r"[\W\d_]+", " ", unicodedata.normalize("NFKC", text).casefold()
    ).strip()


def grams(text):
    return {text[i : i + 5] for i in range(len(text) - 4)} or {text}


def conflicts(strings, splits):
    """Match normalized texts to v1 via character 5-gram Jaccard >= 0.8."""
    marks = defaultdict(set)
    features = {s: grams(s) for s in strings}
    index = defaultdict(list)
    # Jaccard >= .8 requires a match among any floor(n/5)+1 grams.
    # Choosing the rarest first keeps posting lists short.
    freq = Counter(k for gs in features.values() for k in gs)
    for s, g in features.items():
        for key in sorted(g, key=lambda k: (freq[k], k))[: len(g) // 5 + 1]:
            index[key].append(s)
    for partitions in splits.values():
        for part, rows in partitions.items():
            for row in rows:
                for raw in row:
                    g = grams(normalize(raw))
                    for s in {s for k in g for s in index.get(k, ())}:
                        h = features[s]
                        if 5 * min(len(g), len(h)) >= 4 * max(
                            len(g), len(h)
                        ) and 5 * len(g & h) >= 4 * len(g | h):
                            marks[s].add(part)
    return marks


def labels(folder, lang, domain, fetch):
    path = f"{lang}-{domain}.json"
    group = (
        "cldr-annotations-full/annotations"
        if domain == "annotations"
        else "cldr-localenames-full/main"
    )
    ensure(folder / path, f"{ROOT}{group}/{lang}/{domain}.json", FILES[path], fetch)
    obj = json.loads((folder / path).read_text(encoding="utf-8"))
    if domain == "annotations":
        return {
            key: v["tts"][0]
            for key, v in obj["annotations"]["annotations"].items()
            if len(v.get("tts", [])) == 1
        }
    return {
        k: v
        for k, v in obj["main"][lang]["localeDisplayNames"][domain].items()
        if "-alt-" not in k
    }


def filter_rows(rows, marks):
    counts = Counter()
    blocked = Counter()
    seen = [Counter(map(normalize, col)) for col in zip(*rows)]
    kept = []
    for row in rows:
        key = tuple(map(normalize, row))
        overlap = set().union(*(marks.get(s, ()) for s in key))
        if overlap:
            counts["overlap"] += 1
            blocked.update(overlap)
        elif any(not s or c[s] > 1 for s, c in zip(key, seen)):
            counts["ambiguous_or_empty"] += 1
        elif key[0] in key[1:]:
            counts["identical_to_target"] += 1
        else:
            kept.append(row)
    return kept, {
        "shared": len(rows),
        "overlap_by_partition": dict(sorted(blocked.items())),
        "excluded": dict(counts),
        "eligible": len(kept),
    }


def evaluate(encoder, rows):
    z = [encoder.encode(col) for col in zip(*rows)]
    results = {}
    for lang, other in zip(LANGS[1:], z[1:]):
        matrix = other @ z[0].T
        ranks = (matrix >= np.diag(matrix)[:, None]).sum(1)
        results[lang + "_lb"] = {
            "top1": int((ranks == 1).sum()),
            "top5": int((ranks <= 5).sum()),
        }
    return results


def run(folder, fetch, score):
    splits = prepare(folder, fetch)
    result = {
        "cldr": "49.1.0",
        "revision": REVISION,
        "split_text_occurrences": sum(
            len(r) for task in splits.values() for rows in task.values() for r in rows
        ),
        "domains": {},
    }
    if score:
        encoder = Encoder()
        result["fingerprint"] = encoder.fingerprint
    for name in ("annotations", "languages", "territories"):
        columns = [labels(folder, lang, name, fetch) for lang in LANGS]
        shared = sorted(set.intersection(*(set(c) for c in columns)))
        rows = [tuple(c[k] for c in columns) for k in shared]
        marks = conflicts({normalize(s) for row in rows for s in row}, splits)
        kept, stats = filter_rows(rows, marks)
        stats["lb_available"] = len(columns[0])
        if score:
            stats["retrieval"] = evaluate(encoder, kept)
        result["domains"][name] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.fetch, args.score), indent=2))
