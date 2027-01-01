"""Reconstruct the exact CC0 training split and independently encode each partition."""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from letzembed import Encoder
from letzembed.resources import ensure

HERE = Path(__file__).resolve().parent
SOURCES = {
    "lu-fr-de-en.zip": (
        "https://download.data.public.lu/resources/meisproochegen-iwwersetzungskorpus-fir-dletzebuergescht/20260508-134457/lu-fr-de-en.zip",
        "bd8316e17f59c0e316c45f3f83add2dd8775a2426a8d1a95013bf2e57584e163",
    ),
    "lod.zip": (
        "https://download.data.public.lu/resources/letzebuerger-online-dictionnaire-lod-linguistesch-daten/20261218-123654/261218-new-lod-art.zip",
        "9ac4cfd93d04239c0461c2374358999226cb083c588345807b175c9f56168413",
    ),
}


def phrase(node):
    tokens = [
        c.text.strip()
        for c in node
        if c.tag in ("word", "inflectedHeadword") and c.text
    ]
    text = re.sub(r" +([,.;:!?])", r"\1", " ".join(tokens))
    return re.sub(r"(['’]) +", r"\1", text)


def clean(text):
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]*>|\{\\[^}]+\}", " ", text)
    text = re.sub(r"\n\s*[-–—]", " | ", text)
    return " ".join(text.split())


def prepare(folder, fetch=False):
    for name, (url, digest) in SOURCES.items():
        ensure(folder / name, url, digest, fetch)
    with zipfile.ZipFile(folder / "lu-fr-de-en.zip") as archive:
        rows = sorted(
            (
                json.loads(line)
                for line in archive.read("LU-FR-DE-EN/LU-FR-DE-EN.jsonl").splitlines()
            ),
            key=lambda row: int(row["id"]),
        )
    parallel = [[r.get(k) for k in ("en", "lb", "fr", "de")] for r in rows]
    gloss = []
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
                        gloss.append(
                            (
                                entry.attrib["id"],
                                meaning.get("id"),
                                phrase(ex.find("text")),
                                explanation,
                            )
                        )
            entry.clear()
    raw = {"parallel": parallel, "gloss": [(x, y) for _, _, x, y in sorted(gloss)]}
    manifest = json.loads((HERE / "splits.json").read_text(encoding="utf-8"))
    expected = json.loads(
        (HERE.parent / "src/letzembed/retrieval/training.json").read_text(
            encoding="utf-8"
        )
    )["splits"]
    result = {}
    for task, parts in manifest.items():
        result[task] = {}
        for part, ids in parts.items():
            lines = [list(map(clean, raw[task][i])) for i in ids]
            if (
                hashlib.sha256(json.dumps(lines).encode()).hexdigest()
                != expected[task][part]["sha256"]
            ):
                raise ValueError(f"{task} {part} split mismatch")
            result[task][part] = lines
    return result


def features(data, part, encoder):
    texts = sorted(
        {t for task in data.values() for row in task[part] for t in row},
        key=lambda t: (len(t), t),
    )
    matrix = np.vstack(
        [encoder.features(texts[i : i + 64]) for i in range(0, len(texts), 64)]
    )
    pos = {t: i for i, t in enumerate(texts)}
    return {
        task: matrix[[[pos[t] for t in row] for row in parts[part]]]
        for task, parts in data.items()
    }


def feature_record(part, arrays):
    from letzembed.encoder import fingerprint

    reference = json.loads(
        (HERE.parent / "src/letzembed/retrieval/training.json").read_text(
            encoding="utf-8"
        )
    )["splits"]
    if set(arrays) != set(reference):
        raise ValueError("Unexpected feature keys")
    hashes = {}
    for task, values in arrays.items():
        shape = (reference[task][part]["n"], 4 if task == "parallel" else 2, 768)
        if (
            values.shape != shape
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid feature array")
        hashes[task] = hashlib.sha256(np.ascontiguousarray(values)).hexdigest()
    return {
        "protocol": "cls-f32-64-256-v1",
        "split": part,
        "encoder": hashlib.sha256(fingerprint().encode()).hexdigest(),
        "texts": {task: parts[part]["sha256"] for task, parts in reference.items()},
        "arrays": hashes,
    }


def load_partition(folder, part):
    if part not in ("train", "dev", "test"):
        raise ValueError("Unknown training partition")
    with np.load(folder / (part + ".npz"), allow_pickle=False) as archive:
        arrays = dict(archive)
    manifest = folder / (part + ".features.json")
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        expected = json.loads(
            (HERE / "feature-hashes.json").read_text(encoding="utf-8")
        )[part]
    if feature_record(part, arrays) != expected:
        raise ValueError("Feature mismatch. Rebuild the training cache.")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Download the two pinned CC0 archives"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Skip model inference"
    )
    args = parser.parse_args()
    data = prepare(args.cache, args.fetch)
    print("All six split checksums verified.", flush=True)
    if args.verify_only:
        return
    encoder = Encoder()
    encoder.tok.enable_truncation(max_length=256)
    for part in ("train", "dev", "test"):
        path = args.cache / (part + ".npz")
        if path.exists():
            raise FileExistsError(
                f"Choose a fresh training cache. {path} already exists."
            )
        arrays = features(data, part, encoder)
        with path.open("xb") as f:
            np.savez(f, **arrays)
        with (args.cache / (part + ".features.json")).open(
            "x", encoding="utf-8"
        ) as file:
            json.dump(feature_record(part, arrays), file, indent=2)
        print(part, flush=True)


if __name__ == "__main__":
    main()
