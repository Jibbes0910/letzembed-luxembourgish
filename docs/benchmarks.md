# Finding a translation among candidate sentences

A translation memory contains sentences that have already been translated. Given a new query, an embedding model can rank those sentences by similarity. **Top-1 accuracy** measures how often the first result is the designated translation. The size of the candidate pool, the writing style and the presence of other valid matches all affect that number.

## Three translation checks

| Collection | Candidate pool per direction | LëtzEmbed v1 | Experimental Retrieval |
| --- | --- | ---: | ---: |
| [Tech-in-GOV](training.md) | 1,144 aligned segments per language | 98.2% English, 98.9% French, 99.2% German → Luxembourgish | Not evaluated here |
| [Universal Declaration of Human Rights](evaluation.md) | 50 paragraphs per language | 300/300 | 296/300 |
| [Tatoeba](https://github.com/Helsinki-NLP/Tatoeba-Challenge/tree/0a284469be4d596cecc128a02ac43b0f1bd1ceed/data/release/test) | 347 German, 293 English and 292 Dutch pairs with Luxembourgish | 70.71% | 70.56% |

Tech-in-GOV tests held-out text from the same source used in training. The scores use [cached batched features](../training/results.json). The declaration tests a different source but reuses the same 50 paragraph concepts in six directions. Tatoeba requires the exact aligned row even when other translations are plausible. Average accuracy across its six directions gives each language pair equal weight. These tasks have different difficulty levels, so their percentages should be interpreted separately.

## Four-task comparison

[Philippy et al. (COLING 2025)](https://aclanthology.org/2025.coling-main.753.pdf) evaluated Luxembourgish sentence embeddings on four tasks. The published figures and our rerun are shown separately. Each row uses one fixed encoder for all four tasks. The scores exclude hand-written factual features and pair classifiers.

| Model | Cross-language classification | Translation matching | Zero-shot classification | Paraphrase choice |
| --- | ---: | ---: | ---: | ---: |
| LuxEmbedder, published | 83.39% | 70.24% | 65.59% | 52.24% |
| LuxEmbedder, rerun | 83.50% | 70.23% | 65.39% | 52.24% |
| LëtzEmbed v1 | 80.09% | 70.71% | 42.84% | 35.26% |
| LëtzEmbed Balanced, two encoders | 83.70% | 70.54% | 55.49% | 38.78% |
| LëtzEmbed Retrieval, three encoders | 85.62% | 70.56% | 65.69% | 35.26% |

The [v1 encoder](model-card.md) uses quantized LaBSE and a learned projection. Balanced combines full-precision LaBSE using the v1 projection with multilingual E5-large. Retrieval adds multilingual E5-large-instruct with a fixed topic instruction on every input. Each branch reduces the weight of directions that vary within aligned translation groups and dictionary pairs. The normalized branches contribute 26.25%, 48.75% and 25% of cosine similarity respectively. Both experimental models require their own indexes.

### What the differences mean

| Retrieval minus LuxEmbedder rerun | Difference in percentage points | Paired 95% interval |
| --- | ---: | ---: |
| Cross-language classification | +2.12 | −1.59 to +6.03 |
| Translation matching | +0.33 | −1.20 to +1.94 |
| Zero-shot classification | +0.29 | −5.00 to +5.49 |
| Paraphrase choice | −16.99 | −23.72 to −10.90 |

The first three intervals include zero. The clearest change from Balanced is the gain of 10.20 points on zero-shot classification, with a paired interval of +6.67 to +13.92. Paraphrase accuracy declined. The intervals use 5,000 paired bootstrap draws, keeping decisions on the same document together and grouping translation or paraphrase examples connected by shared text. They describe fixed models and exclude model-selection uncertainty. Development results guided selection, and these benchmarks have been examined in earlier experiments.

### Evaluation protocol

- **Translation matching.** The August 2021 public Helsinki-NLP release contains 932 pairs. The paper’s reported percentages imply slightly different counts. We kept every row and broke cosine ties in file order. Excluding one pair with a normalized match in the dictionary training data gave 70.62% for Retrieval and 70.29% for LuxEmbedder.
- **Cross-language classification.** For each of six source languages, a linear classifier trained on 701 labeled [SIB-200](https://huggingface.co/datasets/Davlan/sib200/tree/38977a667f6fc264d5c26ec57a01e16db040b358) texts with frozen embeddings. We selected the lowest-loss checkpoint on 99 source-language development texts, then evaluated on 204 Luxembourgish texts. Results average English, French, German, Japanese, Russian and simplified Chinese across four seeds. Each run used 500 full-batch Adam epochs at a learning rate of 0.01.
- **Zero-shot classification.** Each Luxembourgish document competes against seven topic names using each of the five templates from Appendix B.2.2. We averaged the five accuracies. No SIB labels were used to fit embedding weights. Luxembourgish development accuracy informed configuration selection.
- **Paraphrase choice.** Each [ParaLux](https://huggingface.co/datasets/fredxlpy/ParaLux) anchor has two alternatives. The correct sentence must score strictly higher by cosine similarity. Retrieval chose it 110 times out of 312, compared with 163 for LuxEmbedder.

See [source credits](../NOTICE.md) for the encoders and evaluation datasets.
