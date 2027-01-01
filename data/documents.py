"""Score the published four-language retrieval benchmark on its original labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from letzembed import Encoder
from letzembed.resources import ensure
from training.prepare import prepare

from .cldr import LANGS, conflicts, normalize

REVISION = "809f72b2198ac029b3986c05daf3760b5942b483"
URL = f"https://raw.githubusercontent.com/digitranslu/multilingual-rag-benchmark/{REVISION}/data/"
FILES = {
    "corpus": "a9605860486e90f90c5616d3e0e723e257213d01886bebcf93fff2d8df98aa3e",
    "labels": "a643fe25e18aaa9cd3e1c02bcfe3ddb9c57840cdf14bb8f45a8ab7b7fea00a7a",
    "queries": "30ef6eca6cc364c5c5c2e614ad1f3b00a6b2679722b70d28b2fa8d9e7e6fe025",
}


def score(corpus, queries, labels, sim):
    stats = {}
    for lang in LANGS:
        pairs = defaultdict(dict)
        for q, scores in zip(queries, sim, strict=True):
            if q["language"] != lang:
                continue
            label = labels[q["query_id"]]
            if not label["answerable"]:
                continue
            target = next(
                i for i, d in enumerate(corpus) if d["doc_id"] == label["gold_doc_id"]
            )
            pairs[q["pair_id"]][q["wording"]] = bool(
                np.sum(scores >= scores[target]) == 1
            )
        if len(pairs) != 5:
            raise ValueError("Unexpected number of answerable pairs")
        stats[lang] = {
            k: sum(p[k] for p in pairs.values()) for k in ("original", "paraphrase")
        }
        stats[lang]["both"] = sum(all(p.values()) for p in pairs.values())
    return stats


def run(folder, fetch):
    rows = {}
    for name, digest in FILES.items():
        path = folder / (name + ".jsonl")
        ensure(path, URL + path.name, digest, fetch)
        rows[name] = list(
            map(json.loads, path.read_text(encoding="utf-8").splitlines())
        )
    queries, corpus = rows["queries"], rows["corpus"]
    labels = {r["query_id"]: r for r in rows["labels"]}
    texts = [r["text"] for r in corpus] + [r["question"] for r in queries]
    if conflicts({normalize(s) for s in texts}, prepare(folder, fetch)):
        raise ValueError("Document or query overlaps adaptation splits")
    encoder = Encoder()
    vectors = encoder.encode(texts)
    scores = vectors[len(corpus) :] @ vectors[: len(corpus)].T
    active = [i for i, r in enumerate(corpus) if r["status"] == "current"]
    return {
        "revision": REVISION,
        "fingerprint": encoder.fingerprint,
        "no_answer_excluded": sum(not r["answerable"] for r in labels.values()),
        "all": score(corpus, queries, labels, scores),
        "current": score(
            [corpus[i] for i in active], queries, labels, scores[:, active]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.fetch), indent=2))
