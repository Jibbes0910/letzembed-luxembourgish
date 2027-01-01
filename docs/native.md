# Task-specific adaptation of LaBSE

Can changing attention inside LaBSE help with Luxembourgish vocabulary and transcript matching? Two experiments start independently from the same [original LaBSE release](https://huggingface.co/sentence-transformers/LaBSE/tree/836121a0533e5664b21c7aacc5d22951f2b8b25b). Both use the original float32 transformer, tokenizer and dense projection. The packaged retrieval model uses a different, quantized transformer and a different projection. Its scores are a separate comparison.

| Task | Training rows | Development rows | Test rows | Original LaBSE | Selected checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Contextual synonym choice](../training/native-syn.json) | 1,024 | 123 | 270 | 211/270 (78.1%) | 233/270 (86.3%) |
| [Transcript matching](../training/native-speech.json) | 1,024 | 512 | 512 | 512/512 | 512/512 (original) |

## What the tasks measure

**Synonyms.** The input is a Luxembourgish dictionary example. The model scores an existing synonym and an unrelated word independently against the example. Neither the target lemma nor its position is added to the example. Epoch three increased the number of correct development answers from 108 to 119 of 123. The held-out gain was 22 answers, or 8.1 percentage points. The unrelated alternative can be an easy distractor. These results provide no estimate of sentence paraphrase accuracy.

The selected checkpoint corrected 34 previously wrong answers and missed 12 previously correct ones. Neither run produced a score tie. On the 206 test rows where both candidates shared equal normalized character five-gram overlap with the context, correct answers rose from 158 to 177. This subset check helps assess a spelling shortcut. It is part of the same test and was calculated after selection. A second same-seed run reproduced the adapter bytes and test counts.

The [synonym preparation protocol](synonyms.md) uses [LETZ-SYN v2](https://huggingface.co/datasets/fredxlpy/LETZ/tree/3f37054cde8ea01b89126abf8d3252b5bd6fa783/v2.0/LETZ-SYN) by Fred Philippy, Shohreh Haddadan and Siwen Guo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It filters and recombines published labels within the same context and sense. Labels can recur across examples within a split. The target for each question is restricted to that row’s two candidates.

**Speech.** Each query is a verbatim transcript. Its paired standard transcript competes with the rest of the 512 candidate texts. The model receives no audio. The [ZLS Schreifmaschinn CC0 corpus](https://data.public.lu/fr/datasets/schreifmaschinn-trainingsdaten-cc0/) supplies the aligned texts. The [speech protocol](speech.md) separates publishers across partitions and screens for duplicates. All four training epochs tied the baseline on the development sample, so the selector kept the baseline. Both test columns therefore refer to the same weights. This task has a ceiling effect. It cannot demonstrate an improvement in normalization or speech recognition.

## Design

The [training command](../training/native.py) reads verified local JSON splits. The CPU budget caps training at 1,024 rows and each evaluation partition at 512. The caps were fixed before scoring. Each oversized partition uses its own Python `random.Random(43).sample` call without replacement. Smaller partitions keep their original order. Reports include SHA-256 digests of the selected rows. Each task verifies the full source hash and rejects normalized strings shared between its sampled partitions. The two fits never share updates. These are existing diagnostics. Unknown exposure during pretraining and the previously inspected test sources limit generalization claims.

Only the query and value projections in block 12 receive rank-eight LoRA updates. The combined 24,576 trainable parameters start with zero output. The first 11 blocks are frozen and cached in memory. In the last block only the first token needs an output, so its query still attends to every unmasked key and value. The integration test checks this optimization against the full block. The encoder rejects texts longer than 256 tokens and returns 768-dimensional unit vectors after the original dense projection, tanh and normalization.

Synonym training minimizes a soft margin loss on positive and negative cosine scores, with margin 0.08 and temperature 0.07. Transcript training uses bidirectional in-batch contrastive loss at temperature 0.05. Other transcripts within a batch act as negatives and may be semantically similar. Each epoch reshuffles rows in length-sorted windows of 128 and shuffles the resulting 32-row batches. Four epochs use AdamW, learning rate 0.001, weight decay 0.01, gradient clipping at norm 1 and dropout disabled.

Selection compares the baseline and trained epochs by development top-one hits, then mean reciprocal rank, then earliest epoch. A tied candidate receives its worst tied rank. The test data enter inference only after selection. The reports describe a single seed. No adapter is installed by these experiments.

## Reproduce

Run from the repository root with Python 3.11–3.13, the optional PyTorch dependencies and curl. Allow approximately 1.9 GB for LaBSE files plus the source archives and transcripts. Use fresh output paths. The two adaptation runs can be performed separately. Supply `--fetch` to the first model run and omit it to require the verified local model cache.

```sh
python -m pip install '.[torch]'
python -m data.synonyms .venv/native-data --fetch --output .venv/syn.json
python -m training.native syn .venv/syn.json .venv/labse .venv/syn-run --fetch
python -m data.speech .venv/native-data .venv/speech.json --fetch
python -m training.native speech .venv/speech.json .venv/labse .venv/speech-run
LABSE_BASE=.venv/labse python -m unittest training.test_native
```

The optional integration check requires the verified LaBSE cache. The reference CPU run used PyTorch 2.8.0, Transformers 4.57.6 and four threads. Hardware and library differences can change floating-point results.

Each output directory contains `report.json` and `adapter.safetensors`. The latter contains only the selected low-rank parameters. Use it with its pinned base and rebuild any indexes for its own embedding space.

```python
from pathlib import Path
from training.native import Native

model = Native(Path(".venv/labse"))
model.restore(Path(".venv/syn-run"))
vectors = model.encode(["Gudde Moien", "Moien"])
print(vectors.shape)  # (2, 768)
```

## Optional linear transformation

The [linear map](../training/lexical_metric.py) learns from positive pairs on top of v1. After creating the synonym splits, run the following from the checkout.

```sh
letzembed setup
python -m training.lexical_metric .venv/syn.json .venv/linear
```

Build a new index for the new vector space. The encoder checks the local report, weight checksum and base fingerprint.

```python
from training.lexical_metric import SynonymEncoder
from letzembed import Index

encoder = SynonymEncoder(".venv/linear")
words = Index(encoder, ["Äddi", "Moien", "Merci"])
print(words.search("Gudde Moien", 1))
```
