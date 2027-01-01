"""Reconstruct time-aligned Luxembourgish speech normalization pairs."""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from letzembed.resources import ensure
from training.prepare import prepare

from .cldr import conflicts, grams, normalize

ROOT = (
    "https://huggingface.co/buckets/denZLS/Schreifmaschinn_Training-Data_CC0/resolve/"
)
TREE = (
    "https://huggingface.co/api/buckets/denZLS/Schreifmaschinn_Training-Data_CC0/tree"
)
MANIFEST = json.loads(
    Path(__file__).with_name("speech-files.json").read_text(encoding="utf-8")
)
SOURCES = {
    "train": ["RTL", "Chambre"],
    "dev": ["Happy-Hippo", "Speakeasy"],
    "test": ["100komma7"],
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def inventory():
    names = {}
    url = TREE
    while url:
        with urlopen(url, timeout=60) as response:
            for r in json.load(response):
                name = r["path"]
                if name.endswith(".json"):
                    names[digest(name)] = name
            nxt = re.search(r'<([^>]+)>; rel="next"', response.headers.get("Link", ""))
            url = nxt.group(1) if nxt else ""
            if url and not url.startswith(TREE + "?"):
                raise ValueError("Unexpected pagination")
    return names


CLUSTERS = json.loads(
    Path(__file__).with_name("speech-clusters.json").read_text(encoding="utf-8")
)


def cluster_id(path):
    """Combine __partNN chunks of the same original recording."""
    return digest(re.sub(r"__part[0-9]+$", "", path.removesuffix(".json")))


def validate_links(names):
    for group, entries in MANIFEST.items():
        for (v, _), (s, _) in entries:
            original = names[v]
            if group in SOURCES["test"] and cluster_id(original) != CLUSTERS[v]:
                raise ValueError("Recording cluster mismatch")
            stem = original.split("/")[-1][:-5]
            if (
                original != f"Verbatim/{group}/{stem}.json"
                or names[s] != f"Normalised/{group}_normalised/{stem}_normalised.json"
            ):
                raise ValueError("Unexpected source pairing")


def read(folder, entry, names):
    key, sha = entry
    path = folder / (key + ".json")
    if names is not None:
        for attempt in range(4):
            try:
                ensure(path, ROOT + quote(names[key]), sha, True)
                break
            except HTTPError as exc:
                if exc.code != 429 or attempt == 3:
                    raise
                time.sleep(min(180, int(exc.headers.get("Retry-After", "60"))))
    else:
        ensure(path, "", sha, False)
    rows = json.loads(path.read_text(encoding="utf-8"))["fragments"]
    if isinstance(rows, dict):
        rows = rows["fragments"]
    return rows


def aligned(left, right):
    def keyed(items):
        result = {}
        for item in items:
            key = (item["id"], Decimal(item["begin"]), Decimal(item["end"]))
            if key in result:
                raise ValueError("Ambiguous fragment")
            result[key] = " ".join(" ".join(item["lines"]).split())
        return result

    a, b = keyed(left), keyed(right)
    if a.keys() != b.keys():
        raise ValueError("Unaligned timestamps or IDs")
    for key in a:
        _, start, end = key
        yield start >= 0 and end > start, [a[key], b[key]]


def reason(valid, row):
    if not valid:
        return "invalid_times"
    if re.search(r"[<>{}\[\]@]|\d{6}|https?://", " ".join(row)):
        return "markers"
    if any(not 20 <= len(t) <= 250 for t in row):
        return "length"
    a, b = map(normalize, row)
    if a == b:
        return "identical"
    x, y = set(a.split()), set(b.split())
    if min(len(x), len(y)) < 4 or 4 * len(x & y) < len(x | y):
        return "weak_alignment"


def near(features, index):
    for h in {item for k in features for item in index.get(k, ())}:
        if 5 * min(len(features), len(h)) >= 4 * max(len(features), len(h)) and 5 * len(
            features & h
        ) >= 4 * len(features | h):
            return True
    return False


def dedup(parts, blocked, stats):
    freq = Counter(
        g
        for rows in parts.values()
        for row in rows
        for text in row
        for g in grams(normalize(text))
    )
    index = defaultdict(list)
    result = {k: [] for k in SOURCES}
    for split in ("test", "dev", "train"):
        for row in parts[split]:
            keys = list(map(normalize, row))
            if any(k in blocked for k in keys):
                stats[split]["v1_overlap"] += 1
                continue
            fs = [frozenset(grams(s)) for s in keys]
            if any(near(g, index) for g in fs):
                stats[split]["duplicates"] += 1
                continue
            for g in fs:
                for k in sorted(g, key=lambda k: (freq[k], k))[: len(g) // 5 + 1]:
                    index[k].append(g)
            result[split].append(row)
        stats[split]["retained"] = len(result[split])
    return result


def keys(parts):
    return {normalize(t) for rows in parts.values() for row in rows for t in row}


def test_clusters(speech_folder, test_rows) -> list[str]:
    """Return recording digests in caller row order, using only verified local test files."""
    lookup = defaultdict(set)
    for source in SOURCES["test"]:
        for pair in MANIFEST[source]:
            cluster = CLUSTERS[pair[0][0]]
            for valid, row in aligned(
                *(read(Path(speech_folder), entry, None) for entry in pair)
            ):
                if reason(valid, row) is None:
                    lookup[tuple(map(normalize, row))].add(cluster)
    result = []
    for row in test_rows:
        candidates = lookup.get(tuple(map(normalize, row)), set())
        if len(candidates) != 1:
            raise ValueError("Unknown or ambiguous test pair")
        result.append(next(iter(candidates)))
    return result


def extract(folder, cache, fetch):
    names = inventory() if fetch else None
    if names is not None:
        validate_links(names)
    stats = {split: Counter() for split in SOURCES}
    parts = {k: [] for k in SOURCES}
    seen = set()
    for part, groups in SOURCES.items():
        counts = stats[part]
        for group in groups:
            for pair in MANIFEST[group]:
                counts["files"] += 1
                for _, sha in pair:
                    if sha in seen:
                        raise ValueError("Repeated file")
                seen.update(sha for _, sha in pair)
                for valid, row in aligned(
                    *(read(folder, item, names) for item in pair)
                ):
                    counts["aligned"] += 1
                    why = reason(valid, row)
                    if why:
                        counts[why] += 1
                    else:
                        parts[part].append(row)
    result = dedup(parts, conflicts(keys(parts), prepare(cache, fetch)), stats)
    return result, {
        "stats": stats,
        "sha256": digest(json.dumps(result, ensure_ascii=False)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pairs, report = extract(
        args.speech or args.cache / "speech", args.cache, args.fetch
    )
    expected = json.loads(
        Path(__file__).with_name("speech-results.json").read_text(encoding="utf-8")
    )
    if report["sha256"] != expected["sha256"]:
        raise ValueError("Reconstructed speech split changed")
    with os.fdopen(
        os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as out:
        out.write(json.dumps(pairs, ensure_ascii=False).encode())
    print(json.dumps(report, indent=2))
