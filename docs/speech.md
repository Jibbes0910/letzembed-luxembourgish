# Speech normalization pairs

The [Zenter fir d’Lëtzebuerger Sprooch (ZLS) Schreifmaschinn CC0 release](https://data.public.lu/fr/datasets/schreifmaschinn-trainingsdaten-cc0/) provides two transcriptions of the same recording. The verbatim version preserves dialect, shortened forms and hesitations. The standardized version follows official spelling and can remove discourse particles. The [bucket license](https://huggingface.co/buckets/denZLS/Schreifmaschinn_Training-Data_CC0/resolve/LICENSE) covers all files in that bucket under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The separate noncommercial edition is excluded.

The task measures whether an encoder places a spoken form near its standardized counterpart. Both sides often share much of their vocabulary. Success here does not establish broad paraphrase understanding or translation accuracy.

| Partition | Sources | Recording file pairs | Matched fragment IDs and times | Retained pairs |
| --- | --- | ---: | ---: | ---: |
| Training | RTL and Chambre | 325 | 14,676 | 10,090 |
| Development | Happy Hippo and Speakeasy | 62 | 1,844 | 847 |
| Test | Radio 100,7 | 88 | 2,136 | 1,187 |
| Total | Five source groups | 475 | 18,656 | 12,124 |

## Alignment and quality controls

- The [manifest](../data/speech-files.json) pins the SHA-256 of every source path and of its contents. Each entry contains the verbatim file first and the standardized file second. A fresh download checks the original directory, filename stem and corresponding normalization suffix. The sample excludes dictionary read-aloud material and the audiobook to focus on broadcasts, public sessions and podcasts.
- The [extractor](../data/speech.py) joins fragments on recording file, fragment ID, decimal start and decimal end. It rejects duplicate composite keys and mismatched sets. IDs alone can repeat within a recording. Three fragments with nonpositive durations were discarded. Some adjacent intervals overlap, so all recording parts from the same source remain together. These checks verify published transcript alignment. No independent audio review was performed.
- All selected fragment metadata carries the same `deu` tag. The official source identifies the recordings as Luxembourgish. The tag is unsuitable for segment-level language filtering, and code switching may remain.
- The filter removes markup, long digit runs, URLs, texts outside 20–250 characters, pairs identical after normalization, and pairs with fewer than four distinct normalized words per side or word-set Jaccard below 0.25. It preserves the original transcription words, collapsing whitespace only. Human-authored transcript variants are a source of positive pairs. Filtering does not certify every retained pair as meaning-equivalent.
- The [overlap screen](../data/cldr.py) compares both sides with all 43,040 v1 text occurrences in training, development and test. It uses NFKC case folding, replaces runs of punctuation, digits and whitespace with spaces, and requires character five-gram Jaccard similarity below 0.8. No v1 matches were found. The same threshold removes 333 duplicates across and within partitions, preferring test, then development, then training. A paired example may resemble its own counterpart. Each side is unique within each partition.
- Source groups isolate recordings, including multipart programmes. Speakers may recur across sources. The overlap screen cannot rule out partial quotations, semantic overlap or exposure during base-model training.

## Reproduce

From the repository root with the package installed, choose a local directory outside the checkout. The command downloads 950 transcript JSON files from the [CC0 bucket](https://huggingface.co/buckets/denZLS/Schreifmaschinn_Training-Data_CC0) and both pinned adaptation archives for overlap verification. Audio is unnecessary. Repeating the command after a network interruption reuses verified files.

```sh
CACHE="$HOME/.cache/letzembed/speech-audit"
python -m data.speech "$CACHE" "$CACHE/pairs.json" --fetch
python -m unittest data.test_speech
```

Omit `--fetch` to require cached inputs. Use a new output filename for each run. UTF-8 output contains `train`, `dev` and `test` lists of `[verbatim, standard]` pairs. The file hash must match [the recorded result](../data/speech-results.json). Keep the generated text local. Public recordings can contain names and other identifiers.

## Recording-level uncertainty

The [cluster mapping](../data/speech-clusters.json) maps each test path digest to the SHA-256 of its verbatim bucket path without the `.json` extension and any trailing `__partNN` marker. The online inventory check confirms this mapping. The 88 test file pairs represent 33 recording stems. After filtering, 32 stems remain, with 1 to 418 pairs each. The largest contributes 35.2% of the test set. Multiple chunks from the same programme recording are related observations. Resample whole recordings together for paired confidence intervals and report the effect of excluding the largest recording.

```python
import json
from pathlib import Path
from data.speech import test_clusters

cache = Path.home() / ".cache/letzembed/speech-audit"
test = json.loads((cache / "pairs.json").read_text(encoding="utf-8"))["test"]
clusters = test_clusters(cache / "speech", test)
assert len(test) == len(clusters) == 1187
assert len(set(clusters)) == 32
```

The helper checks the local test files and resolves both normalized sides of each pair. A missing or ambiguous match raises an error. Cluster IDs are opaque and carry no raw filenames. They are reproducible from the public inventory and should not be used to protect confidential identifiers. The source [CC0 notice](https://huggingface.co/buckets/denZLS/Schreifmaschinn_Training-Data_CC0/resolve/LICENSE) verified for this audit has SHA-256 `dfbaeefa375ee6a4ea93675ac945ca426eb389c9c6871538bb424c7d82074367`.
