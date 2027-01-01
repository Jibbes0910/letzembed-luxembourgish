# Adapting a smaller multilingual encoder

Can a small update inside a transformer improve Luxembourgish retrieval? This experiment adapts [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) with low-rank adaptation (LoRA). The model page identifies the base as Apache 2.0. The experiment downloads the original weights separately. CC0 describes only the adaptation pairs from the [retrieval training recipe](training.md). It makes no claim about the original transformer’s pretraining data.

## Results

Each cell counts queries whose designated match ranked first in the complete target partition. Ties use the first row in source order. The [MiniLM scores](../training/deep-results.json) compare the same frozen checkpoint with its adapters disabled by zero initialization and with the selected adapters enabled. The [LaBSE-based retrieval v1](../training/results.json) column gives a reference for the same partitions.

| Held-out direction | Queries | MiniLM | MiniLM + LoRA | Retrieval v1 |
| --- | ---: | ---: | ---: | ---: |
| English → Luxembourgish | 1,144 | 388 | 576 | 1,123 |
| French → Luxembourgish | 1,144 | 391 | 597 | 1,131 |
| German → Luxembourgish | 1,144 | 431 | 626 | 1,135 |
| Example → explanation | 246 | 127 | 168 | 205 |
| Explanation → example | 246 | 120 | 169 | 203 |

The adapted MiniLM found 188 more English translations and 41 more dictionary explanations than its baseline. Its French and German results improved even though the update used only English and Luxembourgish. Retrieval v1 remained ahead in all five directions. It uses a different transformer, training sample, input limit and precision. This comparison cannot isolate the effect of LoRA versus a learned final projection. It also says little about paraphrase discrimination or negation.

## What changes during training

The [experiment](../training/deep.py) freezes all original parameters. In blocks 11 and 12 it adds a rank-eight update to the query and value projections. Each updated layer adds `2 × (xA)B` to the original output. With four 384-dimensional projections, the update has 24,576 trainable parameters. The original weights are preserved. Token sequences are truncated at 128 tokens. Masked mean pooling and L2 normalization produce 384-dimensional vectors. Keep these separate from 768-dimensional retrieval indexes.

The script samples 2,048 of the 7,679 English–Luxembourgish training pairs without replacement and uses all 1,866 dictionary training pairs. The sample limits CPU and memory costs. An in-memory cache holds outputs from the first ten frozen blocks. The first run uses English–Luxembourgish translation pairs and Luxembourgish dictionary pairs. Within each source, pairs are sorted by the character length of their longer sentence. The first run keeps batch membership fixed and shuffles only batch order each epoch, so each pair sees the same in-batch negatives. Both directions use in-batch contrastive loss at temperature 0.06. The run uses seed 43, batches of up to 32 pairs, AdamW with learning rate 0.002 and weight decay 0.01, gradient clipping at norm 1 and dropout disabled.

Epoch selection maximizes the unweighted mean of the five development accuracies over the baseline and three epochs. The development pools have 768 translation groups and 226 dictionary pairs. Epoch three won. The held-out partitions were scored after selection. The data are established diagnostics. Two complete same-seed runs on the same host produced identical adapter bytes and reports. Robustness across data and seeds remains untested.

The split validator checks every language column in each task and partition for repeated texts after Unicode NFKC, case folding and normalization of punctuation, whitespace and numbers. No duplicate targets were found. Different strings can still express the same meaning, so an unannotated valid alternative may be counted as a mismatch.

## Multilingual follow-up

A second run uses the same 2,048 multilingual training groups with one source language per group, rotating between English (683), French (683) and German (682). The 1,866 dictionary pairs remain unchanged. The script reshuffles pairs within each source in windows of up to four adjacent length-sorted batches every epoch. Both the language mix and the negative sampling change, so the results cannot isolate either effect. The training splits stay fixed. This is an exploratory follow-up using a previously inspected test set.

The third epoch won the development comparison again. The combined changes gained 10 English, 6 French, 19 German and 8 dictionary matches over the first run. Retrieval v1 still leads in each direction.

| Held-out direction | Queries | English + dictionary | Multilingual + dictionary |
| --- | ---: | ---: | ---: |
| English → Luxembourgish | 1,144 | 576 | 586 |
| French → Luxembourgish | 1,144 | 597 | 603 |
| German → Luxembourgish | 1,144 | 626 | 645 |
| Example → explanation | 246 | 168 | 174 |
| Explanation → example | 246 | 169 | 171 |

The [combined reference report](../training/deep-results.json) preserves the initial run at the top level and the second output under `multilingual_followup`.

The best development epoch was the last of the three tested. Longer schedules remain untested.

## Reproduce

From the repository root, use a fresh environment with the optional PyTorch dependencies. These commands create a local adapter and a JSON report. Use a new output directory for each run. After the first successful download, omit `--fetch` to run offline.

```sh
python -m pip install '.[torch]'
python -m training.prepare .venv/training-data --fetch --verify-only
python -m training.deep .venv/training-data .venv/minilm .venv/lora --fetch
python -m training.deep .venv/training-data .venv/minilm .venv/lora-multi --multilingual
MINILM_BASE=.venv/minilm python -m unittest training.test_deep
```

The optional integration test compares the frozen implementation against the original transformer on padded inputs. The recorded CPU run used PyTorch 2.8.0, Transformers 4.57.6, Tokenizers 0.22.2 and four threads. Floating-point kernels can vary across platforms.

To encode sentences with the trained adapter from the source checkout, run

```python
from pathlib import Path
from training.deep import MiniLM

model = MiniLM(Path(".venv/minilm"))
model.restore(Path(".venv/lora"))
vectors = model.encode(["Gudde Moien", "Bonjour"])
print(vectors.shape)  # (2, 384)
```
