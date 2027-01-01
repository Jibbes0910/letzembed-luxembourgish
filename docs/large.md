# Large retrieval model

Use the optional **LëtzEmbed Retrieval** model for multilingual search when topic matching matters alongside translation alignment. The [four-task comparison](benchmarks.md) shows the trade-offs. The default v1 model is smaller, and its translation scores were similar. Both models can miss contradictions.

## Install from a checkout

Use a virtual environment with Python 3.11–3.13 on a platform supported by PyTorch 2.8. The command below uses the CPU and downloads about 5.29 GB of model files in addition to the Python dependencies. Allow extra memory for inference. The instruction-tuned encoder loads in float32.

```sh
python -m pip install ".[torch]"
letzembed setup --large
letzembed encode --large "Wou ass d'Gare?"
```

Setup checks the [pinned revisions, sizes and SHA-256 digests](../src/letzembed/retrieval/large.json) for all three encoders. Files are stored under the large subdirectory of the [model cache](usage.md). Run setup again to replace an incomplete or damaged asset. Encoding uses local files only.

## Build a search index

Supply one sentence per line in a UTF-8 file. Use the same model for documents and queries.

```sh
letzembed index --large sentences.txt translations.index
letzembed search --large translations.index "Where is the station?" -k 3
```

The bundled dictionary vectors use v1. Keep the original file and create a separate large index with `letzembed rebuild --large embeddings/lod.safetensors lod-large.index`. This re-encodes all 4,868 sentences. The web explorer's text search uses v1.

```python
from letzembed import Index, LargeEncoder

encoder = LargeEncoder()
index = Index(encoder, ["Wéi vill kascht et?", "Wou ass d'Gare?"])
print(index.search("Where is the station?", k=1))
```

Keep the encoder loaded between requests. Each sentence produces a unit vector of 2,816 float32 values. LaBSE accepts at most 256 tokens including special tokens. The E5 branches allow 512 including their prefixes. Split longer text before encoding. The index checks the encoder fingerprint and rejects mismatched models.

## How the representation is built

| Branch | Input and pooling | Dimensions | Share of cosine score |
| --- | --- | ---: | ---: |
| [E5-large](https://huggingface.co/intfloat/multilingual-e5-large) | Query prefix, mean over non-padding tokens | 1,024 | 48.75% |
| [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | Full-precision first token followed by the v1 projection and tanh | 768 | 26.25% |
| [E5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct) | Fixed main-topic instruction, mean over non-padding tokens | 1,024 | 25% |

Each branch first normalizes its vectors. The [projection file](../src/letzembed/retrieval/large.safetensors) holds one mean and matrix per branch. Subtract the mean, multiply by the matrix and normalize again. Scale each block by the square root of its score share before concatenating. The dot product then gives the weighted sum of branch similarities. The [implementation](../src/letzembed/large.py) uses the same instruction for every text.

### Estimating the projections

The transformer weights remain frozen. The calibration data come from the [v1 training partitions](training.md). LaBSE and E5-large use 384 four-language Tech-in-GOV groups and all 1,866 LOD pairs. E5-large-instruct uses 192 groups and 384 pairs. Each sample uses a fresh Python random generator seeded with 43 and samples without replacement in manifest order.

1. Average the two source means with equal weight. Subtract this mean from each unit vector and normalize.
2. Within each translation group or example–gloss pair, subtract the group mean. Stack the residuals as rows of a matrix R for each source.
3. Compute RᵀR for each source, scale each matrix to mean eigenvalue one, and average the two matrices to get C.
4. Use the symmetric inverse square root of I + rC as the projection. The regularization multiplier r is 0.25 for E5-large and 1 for the other two branches.

This reduces the influence of directions in which corresponding sentences vary. The supplied weights are sufficient for inference without any training or benchmark files.
