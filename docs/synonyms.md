# Finding a Luxembourgish synonym in context

Can a sentence vector rank a synonym of the illustrated dictionary headword above an unrelated word? This diagnostic uses a restricted subset of [LETZ-SYN v2.0](https://huggingface.co/datasets/fredxlpy/LETZ/tree/3f37054cde8ea01b89126abf8d3252b5bd6fa783/v2.0/LETZ-SYN). Each query is the original example sentence. Both candidate labels are Luxembourgish. Neither the lemma nor its position is supplied to the encoder.

## Results

Retrieval v1 compares independently encoded text and label vectors by cosine similarity. Each comparison contains one positive and one negative, with half credit for a tie. A random choice has 50% expected accuracy. The two controls choose the longer string or the label with higher normalized character five-gram Jaccard similarity to the context.

| Partition | Comparisons | Retrieval v1 | Longer label | Character overlap |
| --- | ---: | ---: | ---: | ---: |
| Development | 123 | 111 / 123 (90.2%) | 58.1% | 62.6% |
| Test | 270 | 222 / 270 (82.2%) | 55.4% | 60.7% |
| Test, equal character overlap | 206 | 164 / 206 (79.6%) | 50.2% | 50.0% |

The overlap control tied on 206 test comparisons. The final row is a diagnostic subset of the preceding row. These scores reflect a two-way synonym task. Unrelated negatives may be easy to reject. No claim follows about sentence paraphrase, subtle sense discrimination or open-vocabulary search. See the [complete results and split hashes](../data/synonyms-results.json).

## Construction

[The script](../data/synonyms.py) verifies the upstream files and reconstructs the dictionary entry and meaning identifiers in all three original retrieval partitions. It groups LETZ-SYN records by entry, meaning, lemma and context. Each group must contain equal numbers of both classes. Contexts mapping to multiple groups after normalization are dropped.

The filter checks entry and meaning IDs against the v1 dictionary partitions. It separately screens each complete context, lemma and candidate string against every v1 translation, example and explanation. Identical and near-duplicate matches use a character five-gram Jaccard threshold of 0.8 after NFKC, case folding and normalization of punctuation, whitespace and digits. Test has priority, then development, then training. Each later partition also excludes identifiers and matching strings from **all** earlier source rows, including those filtered out. No rows move between partitions.

One positive and one negative are selected per remaining group. Where a class has multiple surviving labels, the lowest SHA-256 digest of the context and label determines the choice. This recombines existing class labels only within a single context and sense. The local JSON contains `train`, `dev` and `test` arrays of `[context, positive, negative]` triples. Any subsequent comparison must rank by score independently of column order.

| Partition | Original rows | Context groups | Retained triples |
| --- | ---: | ---: | ---: |
| Training | 9,224 | 3,808 | 1,585 |
| Development | 602 | 298 | 123 |
| Test | 602 | 299 | 270 |

These restrictions change the label distribution, particularly for development and training. Recurrent words inside longer texts, renamed entries across LOD editions, semantic duplicates and pretraining exposure remain possible. The published LOD vector collections can contain these examples and must stay outside the evaluation pipeline. Labels come from the upstream dictionary task, including its automatically sampled negatives. Independent human review of every comparison is unconfirmed.

## Entry clusters and pooled relevance

For analyses over a shared candidate pool, `data.synonyms.test_metadata(cache, test_rows)` verifies the source labels for each normalized test context. It returns an anonymous entry identifier and a set of exact positive strings per query. Multiple examples from the same headword share a cluster even when the senses differ. Positive labels are pooled more narrowly, by entry **and** sense, across the entire original test file. These judgments are incomplete for arbitrary cross-context candidates.

The 270 retained test contexts belong to 266 entries. Two contexts have a second known synonym in the original file. Neither extra string occurs among the retained candidate labels, so each query has one known positive within that pool.

## Reproduction and attribution

After installation, choose a new output file outside the source tree.

```sh
letzembed setup
python -m data.synonyms .venv/syn-cache --fetch --evaluate --output .venv/synonyms.json
python -m unittest data.test_synonyms
```

Omit `--fetch` to require cached source archives. Omitting `--output` produces only aggregate results. Omit `--evaluate` to prepare splits without initializing an encoder.

[LETZ v2.0](https://huggingface.co/datasets/fredxlpy/LETZ/blob/3f37054cde8ea01b89126abf8d3252b5bd6fa783/README.md) by Fred Philippy, Shohreh Haddadan and Siwen Guo, [associated paper](https://aclanthology.org/2024.sigul-1.13/), is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source is based on the July 2026 [LOD linguistic data](https://data.public.lu/fr/datasets/letzebuerger-online-dictionnaire-lod-linguistesch-daten/) under CC0. The derived collection is filtered, paired and reordered. Preserve credit, source, license and modification information with any redistribution of the triples. No source rows are included in the aggregate report.
