# Retrieving translated paragraphs

Can a Luxembourgish query retrieve the corresponding paragraph from a document in another language? This evaluation uses the **Universal Declaration of Human Rights** (UDHR). Its numbered articles provide an alignment that is independent of model scores. None of the four editions was used to choose the projection weights.

## Results

The [large model](large.md) also ran on these same 50 paragraphs. It retrieved 296 of 300 first choices. It scored 49/50 into Luxembourgish from each of English, French and German, 50/50 into English and German, and 49/50 into French. The table below reports the separate v1 evaluation.

Each query competes against all 50 paragraphs in one target language. Each cell reports the number of times the aligned paragraph ranked first. The classifier is disabled.

| Query → target | Retrieval v1 | Hard-negative candidate |
| --- | ---: | ---: |
| English → Luxembourgish | 50 | 50 |
| French → Luxembourgish | 50 | 50 |
| German → Luxembourgish | 50 | 50 |
| Luxembourgish → English | 50 | 50 |
| Luxembourgish → French | 50 | 49 |
| Luxembourgish → German | 50 | 50 |

All aligned paragraphs ranked in the first five. See the [complete results](../evaluation/udhr-results.json) for mean reciprocal rank, model identifiers and the candidate checksum. The [training recipe](training.md) describes the candidate.

The retrieval projection reached the maximum score on this small collection. There are only 50 paragraph concepts, shared across directions, from a single widely reproduced document. These results tell us little about ambiguity in conversation, modern idioms or paraphrases that differ by a negation. The test cannot distinguish improvements beyond the ceiling. It should serve as a regression check.

## Source and alignment

The [United Nations declaration](https://www.un.org/en/about-us/universal-declaration-of-human-rights) is available in multiple translations. This evaluation uses the [archived Unicode editions](https://github.com/wooorm/udhr/tree/d3d38276c91668df9ac4e33e5dac7cd3a14c12b2/declaration) maintained in the UDHR package by Titus Wormer. It selects `ltz`, `eng`, `fra` and `deu_1996`. The [Luxembourgish text](https://github.com/wooorm/udhr/blob/d3d38276c91668df9ac4e33e5dac7cd3a14c12b2/declaration/ltz.html) preserves historical spelling. Its [catalogue](https://github.com/wooorm/udhr/blob/d3d38276c91668df9ac4e33e5dac7cd3a14c12b2/index.js) records stage 4, indicating a reasonably complete transcription under the [archive guidelines](https://github.com/eric-muller/udhr/blob/master/website/contributing.xml). Independent human validation of each extracted paragraph pair is unconfirmed.

The [evaluator](../evaluation/udhr.py) verifies the four source hashes. It discards the preamble, headings and numbering before embedding. All editions must have the same ordered article and paragraph identifiers across articles 1–30 and exactly 50 unique paragraphs. Each paragraph is encoded independently. Scores are cosine similarities between normalized vectors. A tie receives the worst rank in the tied group. Mean reciprocal rank averages the inverse rank of each aligned paragraph.

## Overlap checks

The full run compared 200 evaluation paragraphs with 43,040 text occurrences across the training, development and test splits for the retrieval projection. It found zero matches at a character five-gram Jaccard similarity of 0.8 or higher. Matching uses Unicode NFKC, case folding and normalization of punctuation, whitespace and numbers. Scoring uses the original text. Any match stops evaluation.

This check covers complete rows from Tech-in-GOV and LOD. It cannot rule out partial quotations, paraphrases or exposure during the base model's pretraining.

## Reproduce the evaluation

From the repository root in an environment with the package installed, choose a cache folder outside the checkout. The first run downloads the source editions and both training archives to verify the split contents.

```sh
letzembed setup
CACHE="$HOME/.cache/letzembed/evaluation"
python -m evaluation.udhr "$CACHE/udhr" --training "$CACHE/training" --fetch
python -m unittest evaluation.test_udhr
```

Omit `--fetch` for offline use after setup. To evaluate another projection trained on the same splits, append `--candidate path/to/candidate.safetensors`. The report contains aggregate scores and identifiers only.
