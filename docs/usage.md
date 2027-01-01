# Usage guide

From a source checkout, install with `python -m pip install .` and run `letzembed setup` to encode new sentences.

Setup downloads a pinned LaBSE tokenizer and quantized model (roughly 475 MB) and verifies SHA-256 checksums. Set `LETZEMBED_HOME` before starting Python to change the default cache at `~/.cache/letzembed`. Setup repairs damaged assets. Ordinary inference runs offline. Reuse an encoder across requests to avoid starting the runtime and checking weights repeatedly.

```python
from letzembed import Encoder, Index

encoder = Encoder()
sentences = ["Wéi vill kascht et?", "Wou ass d'Gare?"]
vectors = encoder.encode(sentences)  # float32, shape (2, 768), unit length
index = Index(encoder, sentences)
print(index.search("Where is the station?", k=1))
```

The example shows two ways to use the encoder. Index construction encodes its own documents. Exact cosine search keeps original zero-based row numbers, including duplicates, and breaks ties by source order. The matrix takes about 3 KB per sentence in memory. Split texts longer than 256 tokenizer tokens including special tokens.

## Persistent search

```sh
printf '%s\n' 'Wéi vill kascht et?' "Wou ass d'Gare?" 'Wéini geet den Zuch?' > questions.txt
letzembed index questions.txt questions.index
letzembed search questions.index "Where is the station?" -k 2
```

Use one nonempty UTF-8 sentence per line. In Python use `index.save(path)` and `Index.load(encoder, path)`. Files contain **readable source text** and vectors. Store them in a trusted directory. On POSIX new indexes have mode 0600. Use Python for sensitive queries since shell history and process listings may expose arguments. A checksum detects accidental damage. Only load trusted files. Saving refuses overwrites unless given `replace=True` or CLI `--replace`. Default creation uses a same-directory hard link. Rebuild after changing source text or projection.

## Optional paraphrase comparison

```sh
letzembed setup --rerank
letzembed rank "Haut sinn ech doheem." "Ech sinn haut doheem." "Ech sinn haut net doheem."
letzembed search questions.index "Wou fannen ech d'Gare?" -k 3 --rerank
```

The optional CPU classifier adds about 355 MB. Use `Reranker().rank(query, candidates)` directly or `index.paraphrase(query, reranker, k=5)` for a shortlist. Supply at least two distinct alternatives excluding the query. A pair may use up to 512 tokens. The classifier averages entailment minus contradiction in both directions. It abstains for a top gap at most 0.000001 or a best score at most −0.90. These heuristic thresholds can miss errors. Use plain search for topics and idiom explanations.

For the optional full classifier install `python -m pip install '.[torch]'` on a platform with PyTorch 2.8 wheels, then run `letzembed setup --full` and add `--full` to rank or reranked search. In Python use `Reranker(quantized=False)`. Scores can differ between backends.

## Runtime and data handling

Setup contacts Hugging Face and its download hosts. Training and evaluation downloads also contact the Luxembourg open data portal and GitHub. The hosts receive ordinary connection metadata including the client IP address. Queries and stored texts stay local. Model setup needs about 475 MB of disk space. The full PyTorch classifier adds roughly 574 MB plus its Python dependencies.

An index contains the original texts in readable form. A file checksum protects against accidental corruption and cannot authenticate the publisher. Use only trusted indexes. Each index is limited to 1 GiB. Keep sensitive queries out of shell history by using the Python API. To compare stored rows without a model, use `Index.open_vectors(path).neighbors(row, k=5)`.

## Tests

```sh
python -m unittest discover -s tests
python -m unittest training.test_recipes evaluation.test_udhr
letzembed setup --rerank
LETZEMBED_INTEGRATION=1 python -m unittest discover -s tests
python examples/topk.py
python docs/figures/render.py
```

The environment assignment above uses POSIX syntax. In PowerShell, set `$env:LETZEMBED_INTEGRATION = "1"` first. The timing example measures selection among synthetic scores only.

## Moving an index between machines

Quantized transformer output varies with CPU instructions and runtime kernels. When opening an index for text search, LëtzEmbed re-encodes up to 32 evenly spaced examples. If any cosine falls below 0.95, it warns and re-encodes all texts in memory without modifying the file. This can take several minutes at startup. This sample can miss differences elsewhere. Searching by stored row needs no re-encoding. To avoid repeating that work on every load, create a local copy once on the destination host.

```sh
letzembed rebuild embeddings/lod.safetensors native.index
letzembed search native.index "Wou ass d'Gare?"
```

The operation preserves row order and refuses to overwrite an existing file. It requires the base model and can take several minutes. Both files include readable text.
