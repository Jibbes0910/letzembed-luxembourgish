"""Adapt MiniLM using CC0 pairs with query and value LoRA in two blocks."""

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from transformers import BertConfig, BertModel

from letzembed.resources import checksum, ensure
from training.prepare import prepare

SEED = 43
LAYERS = 10
BATCH = 32
EPOCHS = 3
TRAIN_GROUPS = 2048
LR = 0.002
TEMP = 0.06
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
DIGESTS = {
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",  # gitleaks:allow verified MiniLM tokenizer SHA-256
}


class LoRA(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(layer.in_features, 8) * 0.04)
        self.b = nn.Parameter(torch.zeros(8, layer.out_features))

    def forward(self, x):
        return self.base(x) + 2 * ((x @ self.a) @ self.b)


class MiniLM(nn.Module):
    def __init__(self, root, fetch=False):
        super().__init__()
        for name, digest in DIGESTS.items():
            ensure(
                root / name,
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
                digest,
                fetch,
            )
        config = BertConfig.from_json_file(root / "config.json")
        config._attn_implementation = "eager"
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok.enable_truncation(max_length=128)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        self.model = BertModel(config)
        state = load_file(root / "model.safetensors")
        state.pop("embeddings.position_ids", None)
        self.model.load_state_dict(state)
        self.model.requires_grad_(False)
        for block in self.model.encoder.layer[LAYERS:]:
            att = block.attention.self
            att.query = LoRA(att.query)
            att.value = LoRA(att.value)
        self.eval()

    @torch.no_grad()
    def restore(self, folder):
        report = json.loads((folder / "deep-results.json").read_text(encoding="utf-8"))
        path = folder / "adapter.safetensors"
        if (
            report["model"] != MODEL
            or report["revision"] != REVISION
            or checksum(path) != report["adapter_sha256"]
        ):
            raise ValueError("Unexpected MiniLM checkpoint")
        state = load_file(path)
        params = self.params()
        if state.keys() != params.keys() or any(
            x.shape != params[k].shape
            or x.dtype != torch.float32
            or not torch.isfinite(x).all()
            for k, x in state.items()
        ):
            raise ValueError("Invalid LoRA state")
        for key, value in params.items():
            value.copy_(state[key])

    @torch.no_grad()
    def encode(self, texts):
        if (
            not isinstance(texts, (tuple, list))
            or not texts
            or not all(isinstance(t, str) and t.strip() for t in texts)
        ):
            raise ValueError("Pass a list of non-empty sentences")
        return torch.cat(
            [self(*self.prefix(texts[i : i + 64])) for i in range(0, len(texts), 64)]
        ).numpy()

    def params(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def prefix(self, texts):
        toks = self.tok.encode_batch(texts)
        mask = torch.tensor([t.attention_mask for t in toks], dtype=torch.float32)
        h = self.model.embeddings(input_ids=torch.tensor([t.ids for t in toks]))
        att = (mask[:, None, None, :] - 1) * 10000
        for layer in self.model.encoder.layer[:LAYERS]:
            h = layer(h, attention_mask=att)[0]
        return h, mask

    def forward(self, h, mask):
        att = (mask[:, None, None, :] - 1) * 10000
        for layer in self.model.encoder.layer[LAYERS:]:
            h = layer(h, attention_mask=att)[0]
        return F.normalize(
            (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True), dim=-1
        )


def groups(data, multilingual=False):
    parallel = random.Random(SEED).sample(data["parallel"]["train"], TRAIN_GROUPS)
    languages = [0, 2, 3] if multilingual else [0]
    return [
        [
            (row[languages[i % len(languages)]], row[1])
            for i, row in enumerate(parallel)
        ],
        data["gloss"]["train"],
    ]


def prepare_batches(encoder, paired):
    # Similar-length pairs reduce padding cost. Keep each data source separate.
    for rows in paired:
        rows = sorted(rows, key=lambda r: max(map(len, r)))
        for start in range(0, len(rows), BATCH):
            x, y = zip(*rows[start : start + BATCH])
            if len(x) > 1:
                yield encoder.prefix(list(x + y))


def regroup(batches, rng):
    # Shuffle within each four-batch length window, preserving aligned pairs.
    result = []
    for start in range(0, len(batches), 4):
        bucket = batches[start : start + 4]
        size = max(m.shape[1] for _, m in bucket)
        h = torch.cat(
            [
                F.pad(x, (0, 0, 0, size - x.shape[1])).reshape(2, -1, size, x.shape[2])
                for x, _ in bucket
            ],
            dim=1,
        )
        mask = torch.cat(
            [F.pad(m, (0, size - m.shape[1])).reshape(2, -1, size) for _, m in bucket],
            dim=1,
        )
        idx = list(range(h.shape[1]))
        rng.shuffle(idx)
        for i in range(0, len(idx), BATCH):
            rows = idx[i : i + BATCH]
            result.append((h[:, rows].flatten(0, 1), mask[:, rows].flatten(0, 1)))
    return result


def check_unique(data):
    for task in data.values():
        for rows in task.values():
            for col in zip(*rows, strict=True):
                normalized = {
                    re.sub(
                        r"[\W\d_]+", " ", unicodedata.normalize("NFKC", x).casefold()
                    ).strip()
                    for x in col
                }
                if len(normalized) != len(rows):
                    raise ValueError("Duplicate retrieval texts")


def contrast(z):
    x, y = z.chunk(2)
    logits = x @ y.T / TEMP
    labels = torch.arange(len(x))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def evaluation_cache(encoder, data, part):
    rows = [list(r) for task in data.values() for r in task[part]]
    texts = sorted({t for row in rows for t in row}, key=lambda t: (len(t), t))
    ids = {t: i for i, t in enumerate(texts)}
    batches = [encoder.prefix(texts[i : i + 64]) for i in range(0, len(texts), 64)]
    return batches, {
        k: torch.tensor([[ids[t] for t in row] for row in task[part]])
        for k, task in data.items()
    }


@torch.no_grad()
def measure(encoder, cache):
    batches, indices = cache
    z = torch.cat([encoder(*batch) for batch in batches])
    en, lb, fr, de = z[indices["parallel"]].unbind(1)
    examples, gloss = z[indices["gloss"]].unbind(1)

    def hits(x, y):
        return int(((x @ y.T).argmax(1) == torch.arange(len(x))).sum())

    return {
        "en_lb": hits(en, lb),
        "fr_lb": hits(fr, lb),
        "de_lb": hits(de, lb),
        "example_gloss": hits(examples, gloss),
        "gloss_example": hits(gloss, examples),
    }


def quality(hits, data):
    return sum(
        count / len(data["gloss" if "gloss" in name else "parallel"]["dev"])
        for name, count in hits.items()
    ) / len(hits)


def snapshot(model):
    return {name: x.detach().clone() for name, x in model.params().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--multilingual",
        action="store_true",
        help="Balance English, French and German pairs and regroup batches every epoch",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    data = prepare(args.cache, args.fetch)
    check_unique(data)
    encoder = MiniLM(args.base, args.fetch)
    initial = snapshot(encoder)
    best = initial
    opt = torch.optim.AdamW(encoder.params().values(), lr=LR, weight_decay=0.01)
    dev = evaluation_cache(encoder, data, "dev")
    history = [measure(encoder, dev)]
    print("baseline", history[0], flush=True)
    choice = 0
    paired = groups(data, args.multilingual)
    check_unique({"sample": {"train": paired[0]}})
    sources = [list(prepare_batches(encoder, [rows])) for rows in paired]
    batches = [batch for source in sources for batch in source]
    print("cached", len(batches), flush=True)
    for epoch in range(1, EPOCHS + 1):
        if args.multilingual:
            batches = []
            for source in sources:
                batches.extend(regroup(source, rng))
        rng.shuffle(batches)
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            loss = contrast(encoder(*batch))
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(encoder.params().values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
        history.append(measure(encoder, dev))
        print(epoch, history[-1], flush=True)
        if quality(history[-1], data) > quality(history[choice], data):
            choice = epoch
            best = snapshot(encoder)
    del batches, dev, sources
    path = args.output / "adapter.safetensors"
    save_file(best, path)
    test = evaluation_cache(encoder, data, "test")
    scores = {}
    for name, state in [("unadapted", initial), ("selected", load_file(path))]:
        for key, value in encoder.params().items():
            with torch.no_grad():
                value.copy_(state[key])
        scores[name] = measure(encoder, test)
    report = {
        "model": MODEL,
        "revision": REVISION,
        "seed": SEED,
        "trainable": sum(x.numel() for x in best.values()),
        "train_pairs": {"en_lb": TRAIN_GROUPS, "gloss": len(data["gloss"]["train"])},
        "dev": history,
        "epoch": choice,
        "test": scores,
        "adapter_sha256": checksum(path),
    }
    if args.multilingual:
        report["train_pairs"] = {
            "en_lb": len(range(0, TRAIN_GROUPS, 3)),
            "fr_lb": len(range(1, TRAIN_GROUPS, 3)),
            "de_lb": len(range(2, TRAIN_GROUPS, 3)),
            "gloss": len(data["gloss"]["train"]),
        }
        report["regroup_window"] = 4
    print(report, flush=True)
    (args.output / "deep-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
