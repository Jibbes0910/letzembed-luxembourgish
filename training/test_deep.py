"""Small offline checks for the optional MiniLM adaptation."""

import os
import random
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

HAS_TORCH = all(find_spec(dep) for dep in ("torch", "transformers"))
if HAS_TORCH:
    import torch

    from training.deep import (
        LoRA,
        MiniLM,
        check_unique,
        contrast,
        groups,
        prepare_batches,
        regroup,
    )


@unittest.skipUnless(HAS_TORCH, "requires the torch extra")
class DeepTest(unittest.TestCase):
    def test_initial_state(self):
        layer = LoRA(torch.nn.Linear(8, 12))
        x = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        out = layer(x)
        torch.testing.assert_close(out, layer.base(x), rtol=0, atol=0)
        out.sum().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertGreater(layer.b.grad.norm().item(), 0)

    def test_unique(self):
        check_unique({"task": {"dev": [("a", "b"), ("c", "d")]}})
        with self.assertRaises(ValueError):
            check_unique({"task": {"dev": [("a", "b"), ("c", "B!")]}})

    def test_regroup(self):
        batches = []
        for start, width in [(0, 2), (32, 4)]:
            x = torch.arange(start, start + 32).reshape(-1, 1, 1).expand(-1, width, 1)
            batches.append((torch.cat([x, x + 100]), torch.ones(64, width)))
        found = []
        for h, mask in regroup(batches, random.Random(43)):
            a, b = h[:, 0, 0].chunk(2)
            torch.testing.assert_close(b, a + 100)
            torch.testing.assert_close(mask[:32].sum(1), torch.where(a < 32, 2.0, 4.0))
            found.extend(a.tolist())
        self.assertCountEqual(found, range(64))
        self.assertNotEqual(found, list(range(64)))

    def test_alignment(self):
        x = torch.eye(4)
        aligned = contrast(torch.cat([x, x]))
        crossed = contrast(torch.cat([x, x.flip(0)]))
        self.assertLess(float(aligned), float(crossed))

    def test_groups(self):
        pair = [("example", "gloss"), ("second", "definition")]
        data = {
            "parallel": {"train": [("en", "lb", "fr", "de"), ("a", "b", "c", "d")]},
            "gloss": {"train": pair},
        }
        with patch("training.deep.TRAIN_GROUPS", 2):
            rows = groups(data)
        self.assertEqual(set(rows[0]), {("en", "lb"), ("a", "b")})
        self.assertEqual(rows[1], pair)

        class Capture:
            @staticmethod
            def prefix(texts):
                return texts

        for expected, batch in zip(rows, prepare_batches(Capture(), rows), strict=True):
            self.assertCountEqual(expected, zip(batch[:2], batch[2:]))

    @unittest.skipUnless(
        os.getenv("MINILM_BASE"), "set MINILM_BASE to a verified local model directory"
    )
    def test_frozen_equivalence(self):
        from safetensors.torch import load_file
        from transformers import BertModel

        base = Path(os.environ["MINILM_BASE"])
        enc = MiniLM(base)
        self.assertEqual(sum(p.numel() for p in enc.params().values()), 24576)
        model = BertModel(enc.model.config).eval()
        state = load_file(base / "model.safetensors")
        state.pop("embeddings.position_ids", None)
        model.load_state_dict(state)
        texts = ["Gudde Moien", "Wéi geet et dir?"]
        tokens = enc.tok.encode_batch(texts)
        ids = torch.tensor([t.ids for t in tokens])
        mask = torch.tensor([t.attention_mask for t in tokens])
        with torch.no_grad():
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
            z = torch.nn.functional.normalize(pooled, dim=-1)
        torch.testing.assert_close(torch.from_numpy(enc.encode(texts)), z)
