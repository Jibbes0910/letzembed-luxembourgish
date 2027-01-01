"""Prepare isolated Luxembourgish context and synonym triples from LETZ-SYN v2."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from letzembed import Encoder
from letzembed.resources import ensure
from training.prepare import HERE, clean, phrase, prepare

from .cldr import conflicts, normalize
from .lexical import FILES, REVISION, URL


def original(folder, fetch):
    splits = {}
    for part, key in (("test", "test"), ("dev", "val"), ("train", "train")):
        name = f"LETZ-SYN-{key}.jsonl"
        path = folder / name
        ensure(path, URL + f"LETZ-SYN/{key}.jsonl", FILES[name], fetch)
        splits[part] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
    return splits


def identifiers(folder, data):
    groups = []
    with (
        zipfile.ZipFile(folder / "lod.zip") as archive,
        archive.open("new_lod-art.xml") as xml,
    ):
        for _, entry in ET.iterparse(xml):
            if entry.tag != "entry":
                continue
            for meaning in entry.findall("./microStructure/grammaticalUnit/meaning"):
                for ex in meaning.findall("./examples/example"):
                    explanation = " | ".join(phrase(g) for g in ex.findall("gloss"))
                    if explanation and "|" not in explanation:
                        groups.append(
                            (
                                entry.attrib["id"],
                                meaning.get("id"),
                                phrase(ex.find("text")),
                                explanation,
                            )
                        )
            entry.clear()
    groups.sort()
    manifest = json.loads((HERE / "splits.json").read_text(encoding="utf-8"))["gloss"]
    entries = set()
    senses = set()
    for part, ids in manifest.items():
        for i, row in zip(ids, data["gloss"][part], strict=True):
            entry, sense, ex, gloss = groups[i]
            if [clean(ex), clean(gloss)] != row:
                raise ValueError("Unexpected dictionary provenance")
            entries.add(entry)
            senses.add(sense)
    return entries, senses


def digest(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False).encode()).hexdigest()


def select(rows, blocked, entries, senses):
    groups = defaultdict(lambda: [[], []])
    counts = Counter(normalize(r["text"]) for r in rows)
    stats = Counter()
    for r in rows:
        if r["lang"] != "lb" or r["class"] not in (0, 1):
            raise ValueError("Unexpected label")
        key = (r["entry_id"], r["meaning_id"], r["lemma"], r["text"])
        groups[key][r["class"]].append(r["label"])
    out = []
    for (entry, sense, lemma, text), (neg, pos) in groups.items():
        if not len(pos) == len(neg) > 0:
            raise ValueError("Unbalanced labels")
        if counts[normalize(text)] != len(pos) + len(neg):
            stats["ambiguous_context"] += 1
            continue
        if entry in entries or sense in senses:
            stats["entry_or_sense"] += 1
            continue
        if any(not normalize(t) or normalize(t) in blocked for t in (text, lemma)):
            stats["context_or_lemma"] += 1
            continue
        labels = [
            [l for l in labels if normalize(l) and normalize(l) not in blocked]
            for labels in (pos, neg)
        ]
        if not all(labels):
            stats["label"] += 1
            continue
        p, n = (min(col, key=lambda l: digest([text, l])) for col in labels)
        if normalize(p) == normalize(n):
            stats["same_label"] += 1
            continue
        out.append([text, p, n])
    out.sort(key=digest)
    return out, {
        "source_rows": len(rows),
        "groups": len(groups),
        "removed": dict(stats),
        "eligible": len(out),
        "sha256": digest(out),
    }


def build(folder, fetch=False):
    data = prepare(folder, fetch)
    entries, senses = identifiers(folder, data)
    result = {}
    reports = {}
    splits = original(folder, fetch)
    for part, rows in splits.items():
        pool = [[r["text"], r["lemma"], r["label"]] for r in rows]
        blocked = conflicts({normalize(t) for row in pool for t in row}, data)
        result[part], reports[part] = select(rows, blocked, entries, senses)
        entries.update(r["entry_id"] for r in rows)
        senses.update(r["meaning_id"] for r in rows)
        data[part] = {part: pool}
    return result, reports


def test_metadata(cache, test_rows) -> tuple[list[str], list[set[str]]]:
    """Return anonymous entry clusters and exact same-sense positives in query order.

    All class-one labels in the original test file count, even when a label
    came from another context filtered out of the derived evaluation.
    """
    source = original(Path(cache), fetch=False)["test"]
    by_context = defaultdict(set)
    labels = defaultdict(lambda: [set(), set()])
    positives = defaultdict(set)
    entries = {}
    for row in source:
        if row["lang"] != "lb" or row["class"] not in (0, 1):
            raise ValueError("Unexpected label")
        entry = row["entry_id"]
        key = (entry, row["meaning_id"])
        entries.setdefault(entry, f"entry-{len(entries):04d}")
        context = normalize(row["text"])
        by_context[context].add(key)
        labels[context][row["class"]].add(row["label"])
        if row["class"] == 1:
            positives[key].add(row["label"])
    clusters = []
    known = []
    for text, positive, negative in test_rows:
        context = normalize(text)
        if not context or len(by_context[context]) != 1:
            raise ValueError("Missing or ambiguous test context")
        key = next(iter(by_context[context]))
        neg, pos = labels[context]
        if positive not in pos or negative not in neg or negative in positives[key]:
            raise ValueError("Unexpected test pair or conflicting synonym labels")
        clusters.append(entries[key[0]])
        known.append(positives[key].copy())
    return clusters, known


# This public evaluation helper is not a pytest test when imported.
test_metadata.__test__ = False


def metrics(scores):
    scores = np.asarray(scores)
    wins = int((scores[:, 0] > scores[:, 1]).sum())
    ties = int((scores[:, 0] == scores[:, 1]).sum())
    return {
        "correct": wins,
        "ties": ties,
        "total": len(scores),
        "tie_adjusted_accuracy": (wins + 0.5 * ties) / len(scores),
    }


def lexical(row):
    from .cldr import grams

    a, b, c = (grams(normalize(t)) for t in row)
    return [len(a & x) / len(a | x) for x in (b, c)]


def evaluate(rows, encoder):
    a, b, c = map(encoder.encode, zip(*rows))
    predictions = np.column_stack([(a * b).sum(1), (a * c).sum(1)])
    length = np.array([[len(p), len(n)] for _, p, n in rows])
    overlap = np.array([lexical(row) for row in rows])
    # Exact overlap ties remove the simplest orthographic shortcut.
    tied = overlap[:, 0] == overlap[:, 1]
    return {
        "retrieval_v1": metrics(predictions),
        "longer_label": metrics(length),
        "lexical": metrics(overlap),
        "overlap_ties": {
            "retrieval_v1": metrics(predictions[tied]),
            "longer_label": metrics(length[tied]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        help="New local JSON path for the derived CC BY 4.0 triples",
    )
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    result, reports = build(args.cache, args.fetch)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    report = {"revision": REVISION, "splits": reports}
    if args.evaluate:
        model = Encoder()
        report["encoder"] = model.fingerprint
        report["scores"] = {
            part: evaluate(result[part], model) for part in ("dev", "test")
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
