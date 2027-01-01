# Model card · LëtzEmbed retrieval v1

| Property | Specification |
| --- | --- |
| Task | Cross-language sentence retrieval and nearest-neighbor search |
| Evaluated languages | Luxembourgish, English, German and French |
| Architecture | Frozen quantized LaBSE transformer, first-token pooling, trained affine projection, tanh, L2 normalization |
| Trainable parameters | 590,592 |
| Output | 768 float32 values, unit length |
| Input limit | 256 tokens including special tokens. The API rejects longer inputs. |
| Similarity | Dot product of normalized vectors, equivalent to cosine similarity |
| Runtime | ONNX Runtime on CPU. Queries run offline after setup. |

For the optional 2,816-dimensional model, see [Large retrieval model](large.md).

## From a sentence to a search result

```mermaid
flowchart LR
    A[Document collection] --> B[Shared encoder]
    B --> C[Stored unit vectors]
    Q[New query] --> D[Same encoder]
    D --> E[Query vector]
    C --> F[Cosine search]
    E --> F
    F --> G[Nearest sentences]
    G --> H[Optional pair classifier]
    Q --> H
```

A projection maps the transformer output into a space where aligned sentences should be close. The same encoder serves both sides of a search, so each document can be encoded once. The index scans all rows. It preserves source order for tied scores and stores repeated documents as distinct rows. Model fingerprints prevent mixing incompatible projections.

## Evidence and boundaries

See [training](training.md) for partitions and optimization and [evaluation](evaluation.md) for the independent translation check. The default projection is strongest for finding aligned translations. Using a different domain, historical spelling, code switching or very short fragments can change performance. A grammatical error or negation may leave cosine similarity high. The model generates no new text.

### Paraphrase discrimination

High similarity alone does not establish that two sentences make the same claim. In a two-choice paraphrase test, v1 fell below chance. For closely related alternatives, [rerank the shortlist](usage.md#optional-paraphrase-comparison) and review any facts that matter. The classifier cannot recover candidates omitted by the original search.

The optional classifier averages entailment probability minus contradiction probability in both directions. Its margin is a ranking signal. It has no calibrated interpretation as a probability of correctness.

## Runtime portability

The distributed indexes were computed on Apple silicon. An x86-64 Linux run over 33 dictionary rows found a median cosine of 0.766 and minimum of 0.520 between stored and freshly encoded versions of the same sentences. CPU-dependent quantized inference can therefore affect retrieval. Text search checks a sample and rebuilds in memory when the sample fails. Stored-row browsing uses the original vectors directly. The training metrics reported here have not been independently replicated on every supported processor.

### Optional Luxembourgish comparison features

The [cue experiment](contrasts.md) appends 384 fixed features to the independent vectors. This changes their width to 1,152. Use a separate index for this encoder. Scores on dictionary explanations fell, so default search still uses the original 768 coordinates.
