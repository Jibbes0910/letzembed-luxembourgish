# Data sources and independent retrieval checks

The [retrieval model](training.md) uses Tech-in-GOV and written LOD examples. The following experiments leave its weights unchanged. Source texts stay in a local cache. The repository records pinned identifiers, checksums and aggregate measurements. Source permissions remain specific to each collection.

## Two new tests

### Finding the right document after a question is reworded

[Digital Transformation Luxembourg Sàrl-s (2026), *Multilingual retrieval under paraphrase*, v1.0.0](https://github.com/digitranslu/multilingual-rag-benchmark/releases/tag/v1.0.0) provides eight fictional workshop pages and 48 questions in four languages. A second editor wrote the paraphrases. The [data license](https://github.com/digitranslu/multilingual-rag-benchmark/blob/v1.0.0/LICENSE-DATA.md) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [scorer](../data/documents.py) uses the source questions, original document texts and published relevance labels. It replaces the original retrieval system with the default LëtzEmbed encoder. No headings, reference answers or labels are added to the indexed text.

| Query language | Original wording | Reworded | Both correct |
| --- | ---: | ---: | ---: |
| Luxembourgish | 5/5 | 3/5 | 3/5 |
| French | 5/5 | 4/5 | 4/5 |
| German | 5/5 | 5/5 | 5/5 |
| English | 5/5 | 5/5 | 5/5 |

Each number counts correct first results. A tie for first place counts as a miss. Removing the single retired page from the eight-page collection made no difference to these counts. Eight prompts about an absent fact were excluded because the search engine always returns a result. The same five answerable facts underlie all 20 question pairs, so these results cannot establish differences between languages. [Full report](../data/documents-results.json).

### Cross-language search with very short labels

[Unicode CLDR 49.1.0](https://github.com/unicode-org/cldr-json/tree/72ac80309c11b63a0a67f64211ac10274fa49bf7) provides labels aligned by stable keys. The [Unicode License v3 notice](../data/UNICODE-LICENSE.txt) accompanies the experiment. Keep this notice with any copies of the source data. The [scorer](../data/cldr.py) uses one short name per symbol and excludes alternate language and territory keys. It requires labels in all four languages, removes empty or ambiguous normalized labels, and drops a row whenever any source label equals the normalized Luxembourgish target.

| Domain | Shared keys | Retained | English → LB | French → LB | German → LB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symbol and emoji short names | 1,263 | 1,048 | 468 | 397 | 495 |
| Language names | 593 | 385 | 295 | 273 | 333 |
| Territory names | 288 | 72 | 63 | 57 | 66 |

Each query searched its own domain. Cells count first-place matches to the published key with ties counted as misses. [Full results](../data/cldr-results.json) include top-five counts. Short symbols and compound names expose weaknesses that longer aligned paragraphs can hide. These are editorial labels, without independent judgments on every possible equivalent. They measure exact concept retrieval. They should remain outside training while used for evaluation.

For both probes, the overlap screen compared all input rows to 43,040 text occurrences across the six v1 partitions. No complete row matched at character five-gram Jaccard similarity ≥ 0.8 after NFKC normalization, case folding and replacing punctuation, whitespace and digits with spaces. Partial quotations, other semantic overlap and base-model pretraining exposure remain possible.

## Why the lexical datasets need a separate split

[Philippy, Haddadan and Guo (2024)](https://aclanthology.org/2024.sigul-1.13/) describe the original LETZ tasks. The [v2 data release](https://huggingface.co/datasets/fredxlpy/LETZ/tree/3f37054cde8ea01b89126abf8d3252b5bd6fa783/v2.0) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [audit](../data/lexical.py) normalizes contexts and counts potential overlaps. It leaves out label text. Of 189,304 training pairs, 4,726 contain a context matching a v1 development or test row at the threshold above. These counts include repeated contexts and both positive and negative labels. A safe training split must also isolate dictionary entries, senses and related contexts across partitions. [Counts by subset](../data/lexical-results.json).

## Reproduce the checks

From the repository root with the package installed, choose a local cache outside the checkout. These commands verify the original adaptation archives and the pinned data files before computing scores. Setup is required for scoring. Omit `--fetch` to rerun from the cache.

```sh
letzembed setup
CACHE="$HOME/.cache/letzembed/data"
python -m data.documents "$CACHE" --fetch
python -m data.cldr "$CACHE" --fetch --score
python -m data.lexical "$CACHE" --fetch
python -m unittest data.test_audit
```

The CLDR command also works without `--score` for coverage analysis. Downloads contact the Luxembourg open data portal, GitHub and Hugging Face. The v1 encoder used none of these diagnostics for fitting. Separate experiments use filtered [LETZ-SYN annotations](synonyms.md) and [Schreifmaschinn transcripts](speech.md).
