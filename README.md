# LëtzEmbed

**Find translations of Luxembourgish sentences across languages.**

LëtzEmbed helps you search a translation memory, align bilingual documents and find existing translations of a sentence. For example, an English query can retrieve a Luxembourgish sentence even when the two share no words. The score tells you which candidates to review. It cannot certify a translation or generate a new one.

[Explore the vectors](embeddings/README.md) · [Model card](docs/model-card.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Usage guide](docs/usage.md) · [Sources and terms](NOTICE.md)

## Translation retrieval

The default **LëtzEmbed v1** encoder found the aligned Luxembourgish sentence first for **98.2% of English, 98.9% of French and 99.2% of German queries** on the held-out Tech-in-GOV split. Each query had 1,144 candidates. On a separate [paragraph alignment check](docs/evaluation.md), v1 found the correct paragraph in 300 of 300 searches across six directions. That check uses just 50 distinct paragraphs from one document.

### How the models compare

| Which model should I use? | Default v1 | Optional Retrieval |
| --- | --- | --- |
| Best suited to | Looking up existing translations on a smaller machine | Finding related topics across languages |
| Encoder download | About 485 MB | 5.29 GB, plus PyTorch dependencies |
| Numbers per sentence | 768 | 2,816 |
| Setup | `letzembed setup` | [Install the PyTorch extra](docs/large.md), then `letzembed setup --large` |

Both models search across languages. Retrieval combines three encoders and uses more memory than v1. The bundled dictionary vectors use v1. Build a separate index for Retrieval.

The table shows accuracy on the [four tasks from Philippy et al.](https://aclanthology.org/2025.coling-main.753/). We ran each encoder on the same inputs.

| Task | LuxEmbedder rerun | LëtzEmbed v1 | LëtzEmbed Retrieval |
| --- | ---: | ---: | ---: |
| Translation matching · Tatoeba | 70.23% | **70.71%** | 70.56% |
| Cross-language topic classification · SIB-200 | 83.50% | 80.09% | **85.62%** |
| Zero-shot topic matching · SIB-200 | 65.39% | 42.84% | **65.69%** |
| Paraphrase choice · ParaLux | **52.24%** | 35.26% | 35.26% |

The translation scores are close. Retrieval also scored slightly above LuxEmbedder on both topic tasks, but all three differences fall within sampling uncertainty. LuxEmbedder had a clear advantage on paraphrase choice. A changed date or a missing negation can matter even when the rest of a sentence matches.

[Benchmark methods, uncertainty intervals and results for the previous two-encoder model](docs/benchmarks.md)

## Try a search without downloading a model

From the repository root, install with Python 3.11 or later and look up the nearest sentences to row 892.

```sh
python -m pip install .
letzembed neighbors embeddings/lod.safetensors 892 -k 4
```

![Four nearest sentences to a Luxembourgish sentence about a driver falling asleep at the wheel. The nearest uses Steierrad instead of Steier and scores 0.954. In the full collection the Steier and Renkel examples score 0.964.](docs/figures/neighbors.svg)

The first result describes the same event using a different word for *steering wheel*. The next two describe other driving incidents. This is why a high cosine score is useful for finding candidates but cannot establish that two sentences say the same thing.

The [LOD entry for *Renkel*](https://lod.lu/artikel/RENKEL1) gives another way to say *steering wheel*. Compare **um Steier** with **un der Renkel** in the two bumper-car examples. In the full collection, rows 16,885 and 16,886 are each other’s closest match (cosine **0.964**). Both sentences come directly from the dictionary. The score measures the whole sentences, including the words they share.

```sh
letzembed neighbors embeddings/lod-full.safetensors 16885 -k 1
```

## Model files and vector collections

| Resource | What it contains | When to use it |
| --- | --- | --- |
| [Dictionary vectors](embeddings/lod.safetensors) | 4,868 sentences and their 768-dimensional vectors, 15.2 MB | Explore similarity offline, with no model setup |
| [Full collection](embeddings/README.md) | 56,240 unique examples, available as a separate build | Search a broader range of everyday expressions |
| [Trained projection](src/letzembed/retrieval/letz-v1.safetensors) | A learned weight matrix and bias, 2.36 MB | Encode new text with the LaBSE base model |
| [Large retrieval projections](src/letzembed/retrieval/large.safetensors) | Three matrices and centering vectors, 10.76 MB | [Build a 2,816-dimensional index](docs/large.md) |
| [Training code](training/) | Source verification, split manifest, fitting and evaluation | Reproduce the projection or test a new training strategy |

To encode new text, `letzembed setup` downloads the [quantized LaBSE encoder](https://huggingface.co/Xenova/LaBSE) and tokenizer once (about 485 MB). Stored-row lookup works without this download.

The **vectors** are ready to use. The **weights** turn new sentences into vectors when paired with the base model. The command-line tool and Python API work with both.

## Search with your own words

```sh
letzembed setup
letzembed search embeddings/lod.safetensors "de Chauffer ass um Steier entschlof" -k 3
```

Setup downloads and verifies the LaBSE base model and tokenizer once. Queries then run locally. CPU differences can trigger an in-memory rebuild when opening an index. See [moving an index](docs/usage.md#moving-an-index-between-machines) to save a compatible copy for repeated searches.

```python
from letzembed import Encoder, Index

encoder = Encoder()
sentences = ["Wéi vill kascht et?", "Wou ass d'Gare?"]
index = Index(encoder, sentences)
print(index.search("Where is the station?", k=1)[0]["text"])
# Wou ass d'Gare?
```

For direct access to the matrix, use `Index.open_vectors("embeddings/lod.safetensors").vectors`. To create your own embeddings, call `encoder.encode(sentences)`. The [usage guide](docs/usage.md) covers saving an index, working offline and comparing paraphrases.

## How it learned

The multilingual [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) encoder stays frozen. Training changes the final projection using 7,679 groups of aligned translations and 1,866 pairs of Luxembourgish dictionary examples and explanations. Each training batch rewards matching pairs for ranking above unrelated pairs in both directions.

![Dictionary matching on the development split increased from 77.9 percent to 83.2 percent over six epochs.](docs/figures/learning.svg)

The chart follows the selected training run on the **development set**, which guided model selection. The following table reports separate held-out results. Each query has one designated match in a pool of candidates.

| Retrieval task | First result correct | Top-1 accuracy |
| --- | ---: | ---: |
| English → Luxembourgish | 1,123 / 1,144 | 98.2% |
| German → Luxembourgish | 1,135 / 1,144 | 99.2% |
| French → Luxembourgish | 1,131 / 1,144 | 98.9% |
| Example → explanation | 205 / 246 | 83.3% |
| Explanation → example | 203 / 246 | 82.5% |

These results use [cached, batched features](training/results.json). The interactive encoder processes each input separately to prevent other sentences in the batch from affecting quantization. Results can differ slightly. A [separate evaluation](docs/evaluation.md) tests published translations outside the adaptation data.

## Where it can fail

Translations are easier to retrieve than subtle paraphrases. Two sentences can share a topic and disagree on a person, a date or a negation. An [optional classifier](docs/usage.md#optional-paraphrase-comparison) can compare a shortlist in context.

Use LëtzEmbed for retrieval, exploration and candidate selection. Human review remains important for decisions that depend on exact meaning.

## Explore locally

```sh
python -m pip install ".[web]"
letzembed serve
```

The installed wheel includes the small vector collection. Open [the local explorer](http://127.0.0.1:8765). Select any example and follow its nearest neighbors with no model downloads. After `letzembed setup`, add `--encode` to search with new text, compare sentences or call the [local API](docs/deployment.md).

## License and citation

[Apache 2.0](LICENSE) covers the original software and trained retrieval projection. Original documentation is [CC BY 4.0](LICENSES/CC-BY-4.0.txt). The precomputed LOD vector collections are [CC0](LICENSES/CC0-1.0.txt) to the extent of the contributors’ rights. See [third-party notices](NOTICE.md) and [citation metadata](CITATION.cff).

## Credits

The training data comes from [Zenter fir d’Lëtzebuerger Sprooch](https://data.public.lu/en/organizations/zenter-fir-dletzebuerger-sprooch/), the LOD editorial team and the professional translators supported by Tech-in-GOV. The encoder builds on [LaBSE by Feng et al.](https://aclanthology.org/2022.acl-long.62/). See the [complete credits](NOTICE.md) for all evaluation sources and modifications.
