"""Reproduce the LOD collections from the pinned dictionary XML archive."""

import argparse
import hashlib
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from letzembed import Encoder, Index
from letzembed.resources import verify
from training.prepare import SOURCES, phrase

TEXT_SHA256 = {
    "lod": "b3332a76a674d60d15f086457c957263b72244d32574a85753740f152080a364",
    "lod-full": "f8333da203e63f910d5482395d19c4a3ba90b5325c1f1d59420af5c094e68b78",
}


def extract(path):
    verify(path, SOURCES["lod.zip"][1])
    out = {key: set() for key in TEXT_SHA256}
    with zipfile.ZipFile(path) as archive, archive.open("new_lod-art.xml") as xml:
        for _, entry in ET.iterparse(xml):
            if entry.tag != "entry":
                continue
            for ex in entry.findall(
                "./microStructure/grammaticalUnit/meaning/examples/example"
            ):
                text = phrase(ex.find("text"))
                if not text.strip():
                    continue
                out["lod-full"].add(text)
                gloss = " | ".join(phrase(g) for g in ex.findall("gloss"))
                if gloss and "|" not in gloss:
                    out["lod"].add(text)
            entry.clear()
    for name in out:
        lines = sorted(out[name])
        data = "".join(t + "\n" for t in lines).encode()
        if hashlib.sha256(data).hexdigest() != TEXT_SHA256[name]:
            raise ValueError(f"{name} text checksum mismatch")
        out[name] = lines
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    name = "lod-full" if args.full else "lod"
    texts = extract(args.archive)[name]
    print(f"{len(texts)} verified sentences")
    if args.check_only:
        if list(Index.open_vectors(args.output).texts) != texts:
            parser.error("Index texts differ from dictionary")
    else:
        Index(Encoder(), texts).save(args.output)
