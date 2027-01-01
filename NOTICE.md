# Sources and terms

Copyright 2027 LëtzEmbed contributors

## License map

- Original software, training scripts and the v1 and large retrieval projections are licensed under [Apache 2.0](LICENSE). The v1 projection replaces the upstream dense weights and bias with values optimized on Luxembourgish translations and dictionary usage. The original base model remains separate.
- Original prose and figures in the README and documentation are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Credit “LëtzEmbed contributors”, link to the source and license, and indicate changes. Code examples use Apache 2.0.
- To the extent they hold rights in the precomputed LOD vector collections and their arrangement, the contributors dedicate those rights under [CC0 1.0](LICENSES/CC0-1.0.txt). This covers the bundled lod.safetensors and the separately distributed lod-full.safetensors. The source examples are CC0. Attribution to the dictionary is appreciated.
- Third-party materials retain their own terms. Dataset references and evaluation results do not grant rights to the underlying corpora or external models. The CC0 dedication does not cover the software or model weights.

## Third-party sources

| Component | Origin and changes | Upstream terms |
| --- | --- | --- |
| Retrieval projection | [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) by Feng et al. The final dense weights and bias were modified through contrastive training. The frozen [ONNX export](https://huggingface.co/Xenova/LaBSE) is fetched separately. | [Apache 2.0 notice for the original projection](src/letzembed/retrieval/LICENSE). The ONNX export does not specify a separate license in its model card. It is excluded from distribution. |
| Parallel data | [Tech-in-GOV](https://data.public.lu/en/datasets/meisproochegen-iwwersetzungskorpus-fir-dletzebuergescht/) aligned segments, cleaned and filtered | CC0 |
| Dictionary examples | [Lëtzebuerger Online Dictionnaire](https://data.public.lu/fr/datasets/letzebuerger-online-dictionnaire-lod-linguistesch-daten/), Zenter fir d’Lëtzebuerger Sprooch. Extracted written examples and explanatory gloss pairs. Only written examples accompany the precomputed vectors. | CC0 for source texts |
| Alternative training backbone | [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), fetched separately for the low-rank adaptation experiment | Apache 2.0 per model card |
| Optional pair classifier | [mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) by Moritz Laurer, downloaded separately | MIT per model card |
| External retrieval check | [UDHR translations and methodology](docs/evaluation.md) | [Archive terms](https://github.com/wooorm/udhr#license). No source editions bundled |

## Credits and research references

- **Zenter fir d’Lëtzebuerger Sprooch (ZLS)** publishes the [Lëtzebuerger Online Dictionnaire linguistic data](https://data.public.lu/fr/datasets/letzebuerger-online-dictionnaire-lod-linguistesch-daten/) and the [Méisproochegen Iwwersetzungskorpus fir d’Lëtzebuergescht](https://data.public.lu/en/datasets/meisproochegen-iwwersetzungskorpus-fir-dletzebuergescht/). The professional translators produced French, English and German versions. The Ministry of Digitalisation supported the corpus through Tech-in-GOV 2025. The dictionary examples were extracted, normalized, deduplicated and embedded. The text archives and their CC0 terms remain available from the source pages.
- **Fangxiaoyu Feng, Yinfei Yang, Daniel Cer, Naveen Arivazhagan and Wei Wang**, [Language-agnostic BERT Sentence Embedding](https://aclanthology.org/2022.acl-long.62/), ACL 2022. The package uses the Sentence Transformers projection as a starting point and the separately hosted Xenova ONNX conversion for features.
- **Fred Philippy, Shohreh Haddadan and Siwen Guo**, [LETZ](https://huggingface.co/datasets/fredxlpy/LETZ), for the lexical overlap audit and [LETZ-SYN v2](https://huggingface.co/datasets/fredxlpy/LETZ/tree/3f37054cde8ea01b89126abf8d3252b5bd6fa783/v2.0/LETZ-SYN) for experimental synonym training and evaluation. The [associated paper](https://aclanthology.org/2024.sigul-1.13/) describes LETZ. The v2 data derive from the July 2026 LOD. We filtered, paired, reordered and sampled the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original annotations remain separate.
- **ZLS**, [Schreifmaschinn](https://data.public.lu/fr/datasets/schreifmaschinn-trainingsdaten-cc0/), CC0. We aligned and filtered verbatim and standard transcripts from RTL, Chambre des Députés, Happy Hippo, Speakeasy and radio 100,7 for the speech experiment. No recordings or transcripts are bundled.
- **Unicode, Inc.**, [CLDR](https://github.com/unicode-org/cldr-json), for the label alignment check. The [Unicode License v3](data/UNICODE-LICENSE.txt) accompanies the source package.
- **Digital Transformation Luxembourg Sàrl-s (2026)**, [Multilingual retrieval under paraphrase, v1.0.0](https://github.com/digitranslu/multilingual-rag-benchmark/tree/809f72b2198ac029b3986c05daf3760b5942b483), CC BY 4.0. The evaluation groups existing query pairs by language and excludes unanswerable items. It reports aggregate results only.
- **United Nations** and the translators of the Universal Declaration of Human Rights, the Unicode UDHR project and **Titus Wormer** for the [archived editions](https://github.com/wooorm/udhr). Only article and paragraph identifiers are used to align the filtered text.
- **Moritz Laurer** for the separately fetched classifier, **Sentence Transformers** for the multilingual MiniLM checkpoint and **Hu et al.** for [LoRA](https://arxiv.org/abs/2106.09685). The MiniLM and distillation runs used CC0 texts. The synonym experiments use CC BY 4.0 annotations. The optional experiments do not distribute their teachers, adapters or distilled weights.
- **Orion Weller, Dawn Lawrie and Benjamin Van Durme**, [NevIR](https://arxiv.org/abs/2305.07614), [dataset snapshot](https://huggingface.co/datasets/orionweller/NevIR/tree/6263585072ce3b435ed09658613553fbf4e74184) marked MIT by its authors. **Abhilasha Ravichander, Matt Gardner and Ana Marasović**, [CondaQA](https://aclanthology.org/2022.emnlp-main.598/), supplied the original passage material. The English contrast experiment filters repeated texts across partitions and fits a projection over Moritz Laurer’s mDeBERTa hidden states. No passages, questions or classifier weights are bundled.

## Comparative evaluation

- Fred Philippy, Siwen Guo, Jacques Klein and Tegawende Bissyande, [LuxEmbedder](https://aclanthology.org/2025.coling-main.753/), COLING 2025. The [reference model](https://huggingface.co/fredxlpy/LuxEmbedder) and [ParaLux](https://huggingface.co/datasets/fredxlpy/ParaLux) were used for noncommercial evaluation under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Only aggregate results are reported.
- David Ifeoluwa Adelani et al., [SIB-200](https://aclanthology.org/2024.eacl-long.14/), [data snapshot](https://huggingface.co/datasets/Davlan/sib200/tree/38977a667f6fc264d5c26ec57a01e16db040b358), CC BY-SA 4.0. The five label templates follow Philippy et al.
- Jörg Tiedemann, [Tatoeba Translation Challenge](https://aclanthology.org/2020.wmt-1.139/), and Tatoeba contributors. The [August 2021 test files](https://github.com/Helsinki-NLP/Tatoeba-Challenge/tree/0a284469be4d596cecc128a02ac43b0f1bd1ceed/data/release/test) remain subject to the [upstream terms](https://github.com/Helsinki-NLP/Tatoeba-Challenge#license).
- Liang Wang et al., [Multilingual E5 Text Embeddings](https://arxiv.org/abs/2402.05672). The experimental models use [multilingual E5-large](https://huggingface.co/intfloat/multilingual-e5-large) and [multilingual E5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct).
