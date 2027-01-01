"""Cross-language paragraph retrieval on four aligned UDHR editions."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from letzembed import Encoder
from letzembed.resources import ensure
from training.prepare import prepare

REVISION = "d3d38276c91668df9ac4e33e5dac7cd3a14c12b2"
FILES = {
    "lb": ("ltz", "6aa4cdb8a4c5872dd2f1025ce66bea119709c6d5d9fefdcfe3aab0167726531c"),
    "en": ("eng", "58752a7b2663ddef19cd80e615381eadab3882d236acf5cf44e3d4cb1b8163f2"),
    "fr": ("fra", "586e35569bbbac3604aa1371ac9d300e0eb92d0c0e399839750798d76a88d8da"),
    "de": (
        "deu_1996",
        "f7f9ad1c5f21bf78e3bd85cc20e91bd3558e753de6e9bcc86aa6ef8c0b015bac",
    ),
}


def paragraphs(folder, code, digest, fetch):
    path = folder / (code + ".html")
    url = f"https://raw.githubusercontent.com/wooorm/udhr/{REVISION}/declaration/{code}.html"
    ensure(path, url, digest, fetch)
    data = path.read_bytes()
    # Input is pinned to four known static files. Discard headings and list numbering.
    articles = re.findall(
        r'<article data-number="(\d+)">(.*?)</article>', data.decode("utf-8"), re.DOTALL
    )
    if [int(a) for a, _ in articles] != list(range(1, 31)):
        raise ValueError("Unexpected article structure")
    rows = {
        (int(a), i): t
        for a, body in articles
        for i, t in enumerate(re.findall(r"<p>(.*?)</p>", body), 1)
    }
    if (
        len(rows) != 50
        or len(set(rows.values())) != 50
        or any("<" in t or not t.strip() for t in rows.values())
    ):
        raise ValueError("Unexpected paragraphs")
    return rows


def grams(text):
    key = re.sub(
        r"[\W\d_]+", " ", unicodedata.normalize("NFKC", text).casefold()
    ).strip()
    return {key[i : i + 5] for i in range(len(key) - 4)} or {key}


def check_overlap(eval_texts, inputs):
    # For similarity >= .8 at least one of any floor(n/5)+1 query grams
    # must match. Verify candidate pairs with the complete sets.
    known = [grams(t) for t in eval_texts]
    postings = defaultdict(set)
    for i, features in enumerate(known):
        for g in sorted(features)[: len(features) // 5 + 1]:
            postings[g].add(i)
    count = 0
    for task in inputs:
        for split in ("train", "dev", "test"):
            if not task[split]:
                raise ValueError("Empty partition")
            for row in task[split]:
                for t in row:
                    count += 1
                    features = grams(t)
                    candidates = set()
                    for g in features:
                        if g in postings:
                            candidates.update(postings[g])
                    for j in candidates:
                        if 5 * len(features & known[j]) >= 4 * len(features | known[j]):
                            raise ValueError(
                                "Evaluation paragraph overlaps a supplied split"
                            )
    return count


def ranks(scores):
    # Pessimistic tie handling avoids giving the answer away via row order.
    return np.count_nonzero(scores >= np.diag(scores)[:, None], axis=1)


def evaluate(encoder, corpus):
    vectors = {lang: encoder.encode(d.values()) for lang, d in corpus.items()}
    ranked = {}
    for lang in ("en", "fr", "de"):
        scores = vectors[lang] @ vectors["lb"].T
        ranked[lang + "_lb"] = ranks(scores)
        ranked["lb_" + lang] = ranks(scores.T)
    return {
        k: {
            "queries": len(r),
            "top1": int(sum(r == 1)),
            "top5": int(sum(r <= 5)),
            "mrr": round(float(np.mean(1 / r)), 6),
        }
        for k, r in ranked.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch and verify data files for the requested evaluation",
    )
    parser.add_argument(
        "--training",
        type=Path,
        required=True,
        help="Folder containing the training archives",
    )
    parser.add_argument(
        "--candidate", type=Path, help="Also evaluate a trained projection"
    )
    args = parser.parse_args()
    corpus = {
        lang: paragraphs(args.cache, *spec, args.fetch) for lang, spec in FILES.items()
    }
    if not all(list(d) == list(corpus["lb"]) for d in corpus.values()):
        raise ValueError("Paragraph keys differ between editions")
    tasks = prepare(args.training, args.fetch)
    inputs = [tasks["parallel"], tasks["gloss"]]
    count = check_overlap([t for d in corpus.values() for t in d.values()], inputs)
    result = {"edition": REVISION, "split_text_occurrences_checked": count}
    encoder = Encoder()
    result["retrieval"] = {
        "fingerprint": encoder.fingerprint,
        "metrics": evaluate(encoder, corpus),
    }
    if args.candidate:
        encoder = Encoder()
        encoder.dense = load_file(args.candidate)
        if any(not np.isfinite(t).all() for t in encoder.dense.values()):
            raise ValueError("Nonfinite projection")
        result["candidate"] = {
            "sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
            "metrics": evaluate(encoder, corpus),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
