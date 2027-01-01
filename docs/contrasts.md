# Comparing Luxembourgish statements

The [fixed rules](../src/letzembed/cues.py) add 384 coordinates for quantities, negation, opposing concepts, dates and units. The resulting 1,152 numbers are normalized together. The number features give equal space to the sequence and the sum of individual number codes. This preserves order while allowing partial agreement after reordering. The rules handle decimal commas, grouped thousands and explicit signs. They can still misread dates, mixed locales and ambiguous words. They detect negation markers without resolving their scope.

Use this option for short Luxembourgish statements where quantities or negation matter. It reduced accuracy on dictionary explanations. For general retrieval use the default encoder.

## Try it

Run `letzembed setup` once. The optional encoder uses the same downloaded LaBSE files. Build a fresh index for this vector width. Use the Python API for search.

```python
from letzembed import CueEncoder, Index

encoder = CueEncoder()
index = Index(encoder, ["dee Klengen huet sech um Steier vum Knuppauto d'Zänn ausgeschloen",
                        "de Chauffer ass um Steierrad entschlof"])
print(index.search("de Chauffer ass um Steier entschlof", 1))
```

The example sentences come from the [LOD](../NOTICE.md). This example illustrates the API.

## Training a separate contrast projection

The research recipe pairs two English questions with two passages that differ in meaning. A pair counts as correct only when both questions retrieve the intended passage. This model is separate from the Luxembourgish cue encoder. Its performance on Luxembourgish paraphrases was below v1.

1. Verify the three [NevIR files](https://huggingface.co/datasets/orionweller/NevIR/tree/6263585072ce3b435ed09658613553fbf4e74184). Keep test intact. Reject training or validation rows sharing a normalized text or character five-gram Jaccard similarity of at least 0.8 with a higher-priority split. Reject identical question or document pairs outside test. This leaves 944 training and 219 validation pairs.
2. Freeze [Moritz Laurer’s multilingual mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli). Compare attention-mask means from layers 6, 9, 11 and 12 and the final first token. Within each representation, four grouped training folds nominate a transformation. Groups join shared NevIR ID prefixes and repeated normalized texts. The search compares raw and centered vectors with projections of rank 4, 16, 64, 128 and 256 when enough positive eigenvalues exist.
3. For each training row, compute the direction between its questions and the direction between its passages. A symmetric cross-product rewards directions in which both changes agree. Variants normalize before subtraction or reduce the influence of common topic directions by whitening the pair midpoints with a ridge of 0.1 times the average eigenvalue. Optionally scale each output axis by the square root of its eigenvalue.
4. Choose among nominees and raw representations on validation by complete pairs, breaking ties by individual choices then grid order. The selected layer was also the best raw layer. Layer 9 with whitening and 256 scaled directions got 80 complete pairs versus 33 raw. The experimental encoder pads with zeros to fit a 768-coordinate index. It has a separate fingerprint.

From the checkout, install the optional dependencies. The English experiment downloads NevIR on request. The source credit includes [Weller, Lawrie and Van Durme](https://arxiv.org/abs/2305.07614) and the [CondaQA authors](https://aclanthology.org/2022.emnlp-main.598/). See [source terms](../NOTICE.md).

```sh
python -m pip install '.[torch]'
letzembed setup --full
python -m training.negation .venv/nevir .venv/contrast --fetch
```

Load the resulting local weights with `training.negation.ContrastEncoder(".venv/contrast")`.
