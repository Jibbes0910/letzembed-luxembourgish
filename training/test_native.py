"""Offline sampling, ranking, isolation and final-block consistency checks."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path

HAS_TORCH = all(find_spec(dep) for dep in ("torch", "transformers"))
if HAS_TORCH:
    import torch

    from training.native import Native, objective, rank, sample, validate


@unittest.skipUnless(HAS_TORCH, "requires the torch extra")
class NativeTests(unittest.TestCase):
    def test_sample(self):
        data = {
            "train": list(range(1050)),
            "dev": list(range(9)),
            "test": list(range(600)),
        }
        chosen = sample(data)
        self.assertEqual(chosen, sample(data))
        self.assertEqual(len(set(chosen["train"])), 1024)
        self.assertEqual(chosen["dev"], data["dev"])
        self.assertEqual(len(set(chosen["test"])), 512)

    def test_disjoint(self):
        data = {
            "train": [["word", "pair"]],
            "dev": [["more", "text"]],
            "test": [["hello", "hola"]],
        }
        validate("speech", data)
        data["test"] = [["WoRd!", "new"]]
        with self.assertRaisesRegex(ValueError, "across"):
            validate("speech", data)
        data["test"] = [["fresh", "unit2"], ["hola", "Unit!"]]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate("speech", data)

    def test_ranking(self):
        x = torch.eye(3)
        y = x.roll(1, dims=0)
        self.assertEqual(rank((x, x, y))["top1"], 3)
        self.assertEqual(rank((x, x, x))["top1"], 0)
        self.assertEqual(rank((x, torch.ones_like(x)))["top1"], 0)
        self.assertLess(float(objective((x, x, y))), float(objective((x, y, x))))
        self.assertLess(float(objective((x, x))), float(objective((x, y))))

    @unittest.skipUnless(
        os.getenv("LABSE_BASE"), "set LABSE_BASE for full transformer comparison"
    )
    def test_cls(self):
        model = Native(Path(os.environ["LABSE_BASE"]))
        self.assertEqual(sum(v.numel() for v in model.params().values()), 24576)
        texts = ["Gudde Moien", "Wéi geet et dir?"]
        tokens = model.tok.encode_batch(texts)
        ids = torch.tensor([t.ids for t in tokens])
        mask = torch.tensor([t.attention_mask for t in tokens])
        with torch.no_grad():
            for scale in (0.0, 0.01):
                for key, value in model.params().items():
                    if key.endswith(".b"):
                        value.fill_(scale)
                h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
                expected = torch.nn.functional.normalize(
                    model.proj(h[:, 0]).tanh(), dim=-1
                )
                torch.testing.assert_close(
                    torch.from_numpy(model.encode(texts)), expected
                )
        with self.assertRaises(ValueError):
            model.encode(["Moien " * 300])
