"""Audit LETZ v2 context overlap with the original retrieval corpus."""

import argparse
import json
from pathlib import Path

from letzembed.resources import ensure
from training.prepare import prepare

from .cldr import conflicts, normalize

REVISION = "3f37054cde8ea01b89126abf8d3252b5bd6fa783"
URL = f"https://huggingface.co/datasets/fredxlpy/LETZ/resolve/{REVISION}/v2.0/"
FILES = json.loads(
    Path(__file__).with_name("lexical-sha256.json").read_text(encoding="utf-8")
)


def run(folder, fetch):
    parts = {}
    for name, digest in FILES.items():
        subset, part = name.removesuffix(".jsonl").rsplit("-", 1)
        file = folder / name
        ensure(file, URL + subset + "/" + part + ".jsonl", digest, fetch)
        with file.open(encoding="utf-8") as f:
            parts[name] = [normalize(json.loads(line)["text"]) for line in f]
    known = conflicts(
        {t for rows in parts.values() for t in rows}, prepare(folder, fetch)
    )
    stats = {}
    for name, rows in parts.items():
        stats[name] = {
            "pairs": len(rows),
            "contexts": len(set(rows)),
            "overlap_pairs": sum(s in known for s in rows),
            "dev_or_test_overlap_pairs": sum(
                bool(known.get(s, set()) & {"dev", "test"}) for s in rows
            ),
        }
    return {"revision": REVISION, "results": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.fetch), indent=2))
