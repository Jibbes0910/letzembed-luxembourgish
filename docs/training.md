# Training the retrieval projection

LëtzEmbed starts with [LaBSE](https://huggingface.co/sentence-transformers/LaBSE), a multilingual sentence encoder. Its tokenizer and transformer stay frozen. Training changes a 768 × 768 matrix and a 768-element bias, for 590,592 trainable parameters. For a transformer first-token representation `x`, the result is `normalize(tanh(Wx + b))`. The two vectors in a retrieval comparison can therefore be encoded separately.

## Reproduce the released retrieval weights

Use a fresh checkout with Python 3.11 or later. Run from the repository root in an isolated environment. The two output directories must be new.

```sh
python -m pip install .
python -m unittest training.test_recipes
letzembed setup
python -m training.prepare .venv/training-data --fetch
python -m training.baseline .venv/training-data .venv/rebuilt --fetch
```

Preparation downloads two pinned archives and verifies their SHA-256 digests. Add `--verify-only` to check the splits without running the transformer. The last command retrieves the original LaBSE dense weights. Omit both `--fetch` flags to require local files. The package checks its bundled projection during encoder initialization. Feature extraction runs only the frozen transformer, so the trained projection does not contribute to the features.

The reference run used Python 3.13.17, NumPy 2.6.0 and ONNX Runtime 1.32.0 on macOS. Rebuilding the features from the archives reproduced all six cached float32 arrays exactly. Retraining from those features reproduced the bundled file byte for byte. Its SHA-256 is `725e40bcafc63c15537784b384338f88099d90507526e8f83f2c4b371ac1656a`. Different linear algebra libraries, CPU kernels and runtime versions may change floating-point results. Compare the selected trial, epoch and metrics in the generated results with the [reference training log](../src/letzembed/retrieval/training.json).

## Data and partitions

| CC0 source | Training | Development | Test | Contents |
| --- | ---: | ---: | ---: | --- |
| [Tech-in-GOV](https://data.public.lu/en/datasets/meisproochegen-iwwersetzungskorpus-fir-dletzebuergescht/) | 7,679 | 768 | 1,144 | Aligned English, Luxembourgish, French and German segments |
| [Lëtzebuerger Online Dictionnaire](https://data.public.lu/en/datasets/letzebuerger-online-dictionnaire-lod-linguistesch-daten/) | 1,866 | 226 | 246 | Luxembourgish usage example and a single explanatory gloss |

The [preparation script](../training/prepare.py) pins the May 2026 parallel archive and December 2026 dictionary archive. [Split indices](../training/splits.json) refer to the zero-based positions in the ordered source tables. Parallel rows are sorted by numeric segment ID. Single-gloss examples are sorted by entry, meaning, example and gloss. Reconstructed text must match all six hashes from the original training run.

The original split grouped consecutive parallel segments in blocks of 32 and kept at most one pair per dictionary entry. It filtered missing, short, duplicate and near-duplicate texts, including comparisons to reserved evaluation material using normalized character five-gram Jaccard similarity of at least 0.8. Segments 9761–9824 were also excluded as a contamination buffer. The fixed manifest preserves these choices without requiring downstream benchmark downloads. It cannot rule out every paraphrase shared between sources.

Each partition is encoded separately. Unique strings are sorted by length and then text, padded in groups of 64, and truncated to 256 tokens for this historical training procedure. First-token features are stored as float32. The legacy fingerprint includes the string `f16`, but these training arrays use float32. Dynamic quantization can depend on other strings in a batch. The public sentence API encodes individually and rejects overlength inputs, so its retrieval counts can differ from these training diagnostics.

## Optimization and selection

[The baseline recipe](../training/baseline.py) uses a symmetric contrastive objective. Each aligned pair should score higher than the other partners in the same batch, in both directions. Each parallel row contributes one Luxembourgish sentence paired with English half the time, German a quarter and French a quarter. Dictionary batches pair examples with glosses.

Three six-epoch Adam trials use seed 20270101. One uses parallel data alone and two include dictionary pairs. Development selection weights dictionary retrieval at 35%, English to Luxembourgish at 25%, English to the combined Luxembourgish/French/German representation at 20%, and four other translation directions at 5% each. A trial must also stay within one percentage point of the starting scores on four monitored directions. The selected joint trial used learning rate 0.0003, temperature 0.08 and a 0.008 penalty coefficient on deviation from the starting weights. Epoch six won. The optimizer and epoch selector use training and development data only. Held-out scores informed the subsequent release decision.

## Hard-negative experiment

```sh
python -m training.fit .venv/training-data .venv/experiment
```

[This experiment](../training/fit.py) starts from the bundled projection. It uses only training rows to find 32 nearest group centroids per row, then places similar groups in the same contrastive batch. These are presumed negatives. Similar entries sometimes express compatible ideas, so treating them as mismatches can make the signal noisier.

Development experiments varied learning rate, temperature, dictionary sampling, feature dropout and interpolation with a partially centered, rescaled projection. The final sweep used six configurations, six epochs each and three blending fractions. Selection maximizes mean top-one accuracy over five directions with no direction losing more than two development hits. The [selected trial and all final sweep measurements](../training/results.json) record the exact parameters. The winner retained 5% of the hard-negative projection and 95% of the centered projection. Its development gain was three additional hits across the five directions.

| Held-out top-one hits | Retrieval v1 | Candidate |
| --- | ---: | ---: |
| English → Luxembourgish | 1,123 / 1,144 | 1,123 / 1,144 |
| German → Luxembourgish | 1,135 / 1,144 | 1,135 / 1,144 |
| French → Luxembourgish | 1,131 / 1,144 | 1,130 / 1,144 |
| Example → gloss | 205 / 246 | 204 / 246 |
| Gloss → example | 203 / 246 | 203 / 246 |

Each query searched its entire target partition using cosine similarity. These tests are established within-domain diagnostics. The candidate showed no held-out gain, so the package retains v1. The experimental checkpoint is generated only by the training command.

Feature archives are bound to their ordered split text, extraction protocol, encoder and array hashes by an adjacent JSON record. Older archives without a record must match the [reference hashes](../training/feature-hashes.json). Only use trusted caches. The checks detect accidental mixing and cannot authenticate a modified cache.
