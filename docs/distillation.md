# Distilling an entailment classifier into a sentence encoder

A pair classifier can inspect two sentences together. Searching thousands of rows with that classifier would require thousands of comparisons for every query. This experiment tests whether a sentence encoder can learn some of the classifier's preferences during training and keep the cost of ordinary cosine search at inference time.

**Result.** The distilled projection tied retrieval v1 on all five held-out retrieval counts. It also tied the control trained on shuffled classifier scores. This experiment provides no evidence of a benefit from the classifier's individual judgments. The default projection stays unchanged.

## Procedure

1. Reconstruct the verified [training partitions](training.md). For each of 1,866 Luxembourgish dictionary examples in the training split, pair the original explanation with the highest-scoring alternative explanation in the same split under retrieval v1. All 1,866 explanations were distinct after Unicode NFKC, case folding, punctuation and whitespace normalization. A competing explanation may still be reasonable.
2. Run the fixed, quantized [mDeBERTa classifier](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) over the resulting 3,732 pairs. Each score is the mean entailment probability minus contradiction probability across the two reading directions. Each pair is processed separately to isolate dynamic quantization.
3. Compute a soft training target for the original explanation. For a classifier score difference of `d = original − alternative`, the target is `0.75 + 0.25 × sigmoid(d / 0.5)`. The original pairing stays preferred even where the classifier disagrees. The classifier preferred the original in 1,208 of 1,866 training comparisons (64.7%). Explanations of idioms can omit details in the original sentence, which makes entailment a limited proxy for the task.
4. Starting from retrieval v1, adjust only its projection weights and bias. The student predicts the sigmoid of the difference in cosine similarities divided by 0.08. Minimize binary cross-entropy with an additional gradient of 0.01 times the deviation from v1. Each of three Adam runs uses five epochs of 16 batches, with learning rates 0.00001, 0.00004 and 0.00012.
5. Include the starting projection as epoch zero, then choose the student with the highest mean of five development retrieval accuracies. Ties favor the earliest trial, including epoch zero. The winning run used one epoch at 0.00001. It gained one example-to-explanation match and lost one English-to-Luxembourgish match on development. The example task has fewer queries, so its improvement carries more weight per match.

Two controls repeat the entire development search using the same seeds and batch order. The hard-label control always gives the original pair a target of one. The shuffled control randomly reassigns the teacher margins across examples while preserving their distribution. All three searches had the same 16 options including epoch zero. Each independently chose the first epoch at 0.00001. The equal-budget control rerun followed an earlier comparison with the student schedule fixed, so the held-out results are repeat diagnostics on familiar data.

## Held-out results

Each entry counts the queries for which the designated match ranked first. Translation and dictionary scores use the same [batched feature protocol](training.md) as the v1 reproduction. No classifier runs at evaluation time.

| Query → target | Queries | Retrieval v1 | Student | Hard labels | Shuffled scores |
| --- | ---: | ---: | ---: | ---: | ---: |
| English → Luxembourgish | 1,144 | 1,123 | 1,123 | 1,123 | 1,123 |
| German → Luxembourgish | 1,144 | 1,135 | 1,135 | 1,135 | 1,135 |
| French → Luxembourgish | 1,144 | 1,131 | 1,131 | 1,130 | 1,131 |
| Example → explanation | 246 | 205 | 205 | 205 | 205 |
| Explanation → example | 246 | 203 | 203 | 203 | 203 |
### Did any predictions change?

The student moved just 0.300% relative to v1, measured by the Frobenius norm of the change in the stacked projection and bias divided by the norm of the initial parameters. It changed three top choices from example to explanation and one in the reverse direction, all from one incorrect match to another. No translation decisions changed. The shuffled control moved 0.302% with the same counts of changed choices. The hard-label control moved 0.304% and also lost one French-to-Luxembourgish match. These weak changes limit what the comparison can establish about learning from a teacher.
 The experiment covers one training seed, one teacher and one data source for distillation. It does not establish that other kinds of distillation would fail. See the [complete selection log and checksums](../training/distill-results.json).

## Reproduce

From the repository root, install the package in an isolated environment. Reuse an existing verified training cache by skipping the preparation command. Make sure all three feature archives came from that same preparation run. Choose a new output directory.

```sh
letzembed setup --rerank
python training/prepare.py .venv/training-data --fetch
python -m training.distill .venv/training-data .venv/distillation
python -m unittest training.test_distill
```

The [recipe](../training/distill.py) writes a local `student.safetensors` and `distill-results.json`. Training and evaluation after setup run offline.
