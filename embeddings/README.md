# Luxembourgish dictionary embeddings

These collections contain sentence vectors and the original Luxembourgish usage examples. They use the default retrieval projection. Each row is a complete example, so the same word may occur in multiple contexts.

| Collection | Rows | Matrix | SHA-256 of file |
| --- | ---: | --- | --- |
| [lod.safetensors](lod.safetensors) | 4,868 | 4,868 × 768 | `be2d668d6c26030dc1d2edf5fa67095cc22cdcd8975e22f02b564b03265d7259` |
| lod-full.safetensors | 56,240 | 56,240 × 768 | `9c8a6be5bfdbeaac3eafce8dff46106e184d3d4072f9c632c40d5ab1c1fefb0d` |

The repository includes the smaller index. The full index is a separate 176 MB download under the **Luxembourgish dictionary embeddings** release when available. It can also be regenerated using the commands below. The smaller collection is a subset of the larger one. Training and validation use a more strictly filtered selection of 2,338 pairs across all three partitions, including at most one pair per dictionary entry. Row numbers are local to each file.

## Use the vectors directly

```python
from letzembed import Index

index = Index.open_vectors("embeddings/lod.safetensors")
print(index.texts[892])
print(index.vectors.shape)
print(index.neighbors(892, k=3))
```

The format is [SafeTensors](https://huggingface.co/docs/safetensors/). Other languages can read the same files. The `vectors` tensor is a row-major float32 matrix of unit vectors. Decode the `metadata` uint8 tensor as UTF-8 JSON. Its `texts` array maps row numbers to sentences, `encoder` identifies the embedding space and `version` identifies the schema. The file header includes a digest over the canonical metadata and vector bytes. Only use a trusted source for the file and expected checksum.

## Rebuild or verify

The [LOD linguistic dataset](https://data.public.lu/fr/datasets/letzebuerger-online-dictionnaire-lod-linguistesch-daten/) supplies written examples under CC0. The edition is pinned in [the source manifest](../training/prepare.py). The extractor joins word and inflected headword tokens, normalizes spaces next to punctuation and apostrophes, removes empty strings, deduplicates and sorts by Unicode code point. The small index keeps examples with one nonempty gloss and excludes gloss strings containing a vertical bar. No audio or gloss text is stored in either index.

From the repository root with the package installed, run

```sh
python -m training.prepare .venv/data --fetch --verify-only
python -m training.build_vectors .venv/data/lod.zip embeddings/lod.safetensors --check-only
letzembed setup
python -m training.build_vectors .venv/data/lod.zip .venv/lod-full.safetensors --full
```

The first command verifies both training archives. If you already have the pinned LOD archive, use it directly in the second and fourth commands. Omit `--full` to rebuild the smaller collection at a fresh path. Text hashes must match. Floating-point kernels and serialization can change regenerated file hashes. These indexes include training examples and must be excluded from independent evaluation.

## Reuse

Both vector collections carry the [CC0 dedication](../LICENSES/CC0-1.0.txt) for rights held by the contributors. The dictionary source texts are already CC0. See the [license map](../NOTICE.md) for the separate terms covering software and model weights.
