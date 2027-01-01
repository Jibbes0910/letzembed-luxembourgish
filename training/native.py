"""Independent low-rank experiments with pinned float32 LaBSE and native pairs."""

import argparse
import hashlib
import json
import random
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import BertConfig, BertModel

from data.cldr import normalize
from letzembed.resources import checksum, verify
from training.deep import LoRA, snapshot

REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
URL = f"https://huggingface.co/sentence-transformers/LaBSE/resolve/{REVISION}/"
DIGESTS = {
    "config.json": "b6bd83d561db8d2ccb7f44dafcd945e39bea16dc2819072ffb10adb45608b029",
    "model.safetensors": "77d8e1f2dbab6eb5d3c261ce9d3dbf1e3c69e02938c95f934f94f42c22dfa31f",
    "tokenizer.json": "d09046654dc5151fc313613f16768b6ecc1e5e3bddbc9c8aca209a5f23fe3cd3",  # gitleaks:allow pinned LaBSE tokenizer SHA-256
    "dense.safetensors": "f866c945fa2147ce4940c8ead0b4b20af4217e0f4664bd35f41c2a0967c4fe77",
}
CAPS = {"train": 1024, "dev": 512, "test": 512}
SEED = 43
SOURCES = {
    "syn": "de84c4e7b1ea5a13275bd741aead95dddd977cebab70a8b5534414fead8c1645",
    "speech": "8c453e4089b530604f6aa9324f3beef1c913bc5c87d1837808efe713e67f7d90",
}


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    for name, expected in DIGESTS.items():
        dest = root / name
        if not dest.exists():
            url = URL + (
                "2_Dense/model.safetensors" if name == "dense.safetensors" else name
            )
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp) / name
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "--max-filesize",
                        "1883734344",
                        "--max-time",
                        "1800",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "-fsSL",
                        "--retry",
                        "2",
                        "-o",
                        str(path),
                        url,
                    ],
                    check=True,
                )
                verify(path, expected)
                dest.hardlink_to(path)
        verify(dest, expected)


def validate(task, splits):
    if set(splits) != set(CAPS):
        raise ValueError("Unexpected partitions")
    seen = set()
    for part in CAPS:
        rows = splits[part]
        if not rows or any(
            len(row) != (3 if task == "syn" else 2)
            or not all(isinstance(t, str) and t.strip() for t in row)
            for row in rows
        ):
            raise ValueError("Invalid training rows")
        keys = {normalize(t) for row in rows for t in row}
        if seen & keys:
            raise ValueError("Text repeated across partitions")
        if task == "speech" and any(
            len({normalize(t) for t in col}) != len(col)
            for col in zip(*rows, strict=True)
        ):
            raise ValueError("Duplicate speech candidates")
        seen.update(keys)


def sample(data):
    return {
        part: rows
        if len(rows) <= CAPS[part]
        else random.Random(SEED).sample(rows, CAPS[part])
        for part, rows in data.items()
    }


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


class Native(nn.Module):
    def __init__(self, root):
        super().__init__()
        for name, expected in DIGESTS.items():
            verify(root / name, expected)
        config = BertConfig.from_json_file(root / "config.json")
        config._attn_implementation = "eager"
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        with torch.device("meta"):
            self.model = BertModel(config)
        state = load_file(root / "model.safetensors")
        state.pop("embeddings.position_ids", None)
        self.model.load_state_dict(state, assign=True)
        emb = self.model.embeddings
        emb.position_ids = torch.arange(config.max_position_embeddings).unsqueeze(0)
        emb.token_type_ids = torch.zeros_like(emb.position_ids)
        weights = load_file(root / "dense.safetensors")
        self.proj = nn.Linear(768, 768)
        self.proj.load_state_dict(
            {k.removeprefix("linear."): v for k, v in weights.items()}
        )
        self.requires_grad_(False)
        att = self.model.encoder.layer[-1].attention.self
        att.query = LoRA(att.query)
        att.value = LoRA(att.value)
        self.eval()

    def params(self):
        return {name: x for name, x in self.named_parameters() if x.requires_grad}

    @torch.no_grad()
    def restore(self, folder):
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        path = folder / "adapter.safetensors"
        if report["revision"] != REVISION or checksum(path) != report["adapter_sha256"]:
            raise ValueError("Unexpected adapter")
        self.apply_weights(load_file(path))

    @torch.no_grad()
    def apply_weights(self, state):
        tensors = self.params()
        if state.keys() != tensors.keys() or any(
            v.shape != tensors[k].shape
            or v.dtype != torch.float32
            or not torch.isfinite(v).all()
            for k, v in state.items()
        ):
            raise ValueError("Invalid LoRA state")
        for key, x in tensors.items():
            x.copy_(state[key])

    @torch.no_grad()
    def prefix(self, texts):
        toks = self.tok.encode_batch(texts)
        if len(toks[0].ids) > 256:
            raise ValueError("Text exceeds 256 tokens")
        mask = torch.tensor([t.attention_mask for t in toks], dtype=torch.float32)
        h = self.model.embeddings(input_ids=torch.tensor([t.ids for t in toks]))
        att = (mask[:, None, None, :] - 1) * 10000
        for layer in self.model.encoder.layer[:-1]:
            h = layer(h, attention_mask=att)[0]
        return h, mask

    def forward(self, h, mask):
        # The final block's other output positions never enter CLS pooling.
        block = self.model.encoder.layer[-1]
        att = block.attention.self

        def heads(x):
            return x.reshape(len(h), -1, 12, 64).transpose(1, 2)

        q = heads(att.query(h[:, :1]))
        k = heads(att.key(h))
        v = heads(att.value(h))
        logits = q @ k.transpose(-1, -2) / 8 + (mask[:, None, None, :] - 1) * 10000
        context = (logits.softmax(-1) @ v).reshape(len(h), 1, 768)
        cls = block.attention.output(context, h[:, :1])
        cls = block.output(block.intermediate(cls), cls)
        return F.normalize(torch.tanh(self.proj(cls[:, 0])), dim=-1)

    @torch.no_grad()
    def encode(self, texts):
        if (
            not isinstance(texts, (list, tuple))
            or not texts
            or not all(isinstance(t, str) and t.strip() for t in texts)
        ):
            raise ValueError("Expected sentences")
        return torch.cat(
            [self(*self.prefix(texts[i : i + 32])) for i in range(0, len(texts), 32)]
        ).numpy()


def precompute(model, rows):
    texts = sorted({x for row in rows for x in row}, key=lambda x: (len(x), x))
    cache = {}
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        h, mask = model.prefix(batch)
        for t, x, m in zip(batch, h, mask, strict=True):
            cache[t] = x[: int(m.sum())].clone()
    return cache


def vectors(model, cache, rows):
    inputs = [cache[t] for column in zip(*rows, strict=True) for t in column]
    h = pad_sequence(inputs, batch_first=True)
    mask = (
        torch.arange(h.shape[1])[None, :]
        < torch.tensor([len(x) for x in inputs])[:, None]
    ).float()
    return model(h, mask).chunk(len(rows[0]))


def objective(vec):
    if len(vec) == 3:
        x, pos, neg = vec
        return F.softplus((0.08 - (x * (pos - neg)).sum(1)) / 0.07).mean()
    x, y = vec
    logits = x @ y.T / 0.05
    labels = torch.arange(len(x))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def rank(vec):
    if len(vec) == 3:
        x, pos, neg = vec
        ranks = 1 + ((x * pos).sum(1) <= (x * neg).sum(1)).long()
    else:
        x, y = vec
        scores = x @ y.T
        ranks = (scores >= scores.diagonal()[:, None]).sum(1)
    return {
        "top1": int((ranks == 1).sum()),
        "n": len(ranks),
        "mrr": float((1 / ranks.double()).mean()),
    }


@torch.no_grad()
def measure(model, cache, rows):
    blocks = [vectors(model, cache, rows[i : i + 24]) for i in range(0, len(rows), 24)]
    return rank([torch.cat(col) for col in zip(*blocks, strict=True)])


@torch.no_grad()
def synonym_audit(model, cache, rows, initial, best):
    from data.synonyms import lexical

    chosen = []
    ties = []
    for state in (initial, best):
        model.apply_weights(state)
        blocks = [
            vectors(model, cache, rows[i : i + 24]) for i in range(0, len(rows), 24)
        ]
        x, pos, neg = [torch.cat(col) for col in zip(*blocks, strict=True)]
        margins = (x * pos).sum(1) - (x * neg).sum(1)
        chosen.append(margins > 0)
        ties.append(int((margins == 0).sum()))
    before, after = chosen
    equal = torch.tensor([left == right for left, right in map(lexical, rows)])
    return {
        "gained": int((after & ~before).sum()),
        "lost": int((before & ~after).sum()),
        "score_ties": {"baseline": ties[0], "selected": ties[1]},
        "equal_overlap": {
            "n": int(equal.sum()),
            "baseline": int(before[equal].sum()),
            "selected": int(after[equal].sum()),
        },
    }


def run(model, task, splits, out):
    out.mkdir(parents=True, exist_ok=False)
    initial = snapshot(model)
    best = initial
    history = []
    dev = precompute(model, splits["dev"])
    history.append(measure(model, dev, splits["dev"]))
    print(task, "base", history[-1], flush=True)
    train = precompute(model, splits["train"])
    print(task, "cached", len(train), flush=True)
    rng = random.Random(SEED)
    optimizer = torch.optim.AdamW(model.params().values(), lr=0.001, weight_decay=0.01)
    choice = 0
    rows = sorted(splits["train"], key=lambda row: max(len(train[x]) for x in row))
    for epoch in range(1, 5):
        batches = []
        for i in range(0, len(rows), 128):
            window = rows[i : i + 128]
            rng.shuffle(window)
            batches.extend(window[j : j + 32] for j in range(0, len(window), 32))
        rng.shuffle(batches)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(vectors(model, train, batch))
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(model.params().values()), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        history.append(measure(model, dev, splits["dev"]))
        print(task, epoch, history[-1], flush=True)

        def score(i):
            return history[i]["top1"], history[i]["mrr"]

        if score(epoch) > score(choice):
            choice = epoch
            best = snapshot(model)
    train.clear()
    dev.clear()
    save_file(best, out / "adapter.safetensors")
    test = precompute(model, splits["test"])
    result = {}
    for name, state in (("baseline", initial), ("selected", best)):
        model.apply_weights(state)
        result[name] = measure(model, test, splits["test"])
    report = {
        "task": task,
        "revision": REVISION,
        "seed": SEED,
        "selected_epoch": choice,
        "sizes": {part: len(rows) for part, rows in splits.items()},
        "split_sha256": {part: digest(rows) for part, rows in splits.items()},
        "adapter_sha256": checksum(out / "adapter.safetensors"),
        "dev": history,
        "test": result,
    }
    if task == "syn":
        report["paired"] = synonym_audit(model, test, splits["test"], initial, best)
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(task, "test", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["syn", "speech"])
    parser.add_argument("data", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    verify(args.data, SOURCES[args.task])
    if args.fetch:
        fetch(args.base)
    splits = sample(json.loads(args.data.read_text(encoding="utf-8")))
    validate(args.task, splits)
    run(Native(args.base), args.task, splits, args.output)
