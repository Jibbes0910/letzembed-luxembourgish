"""Loopback API and container access tests without network calls."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from letzembed import Index

WEB = all(find_spec(dep) for dep in ("fastapi", "httpx"))
if WEB:
    from fastapi.testclient import TestClient

    from letzembed.web import create_app


@unittest.skipUnless(WEB, "install the web extra and httpx")
class Web(unittest.TestCase):
    def setUp(self):
        self.index = Index.open_vectors(
            Path(__file__).resolve().parents[1] / "embeddings/lod.safetensors"
        )
        self.base = "http://127.0.0.1:8765"
        self.client = TestClient(create_app(self.index, 8765), base_url=self.base)

    def test_api(self):
        self.assertEqual(self.client.get("/info").json()["rows"], 4868)
        self.assertEqual(
            self.client.post("/search", json={"row": 892, "k": 1}).json()["hits"][0][
                "row"
            ],
            893,
        )
        for payload in (
            {"row": -1},
            {"row": True},
            {"row": 5000},
            {"k": 26, "row": 3},
            {"text": "a", "row": 1},
            {},
        ):
            self.assertEqual(self.client.post("/search", json=payload).status_code, 422)
        self.assertEqual(
            self.client.post("/encode", json={"text": "A"}).status_code, 409
        )
        self.assertEqual(
            self.client.post("/search", json={"text": "A"}).status_code, 409
        )
        self.assertEqual(self.client.post("/search", content=b"x").status_code, 415)
        self.assertEqual(
            self.client.post("/search", json={"text": "A" * 35000}).status_code, 413
        )

    def test_encoder(self):
        enc = Mock(fingerprint=self.index._fingerprint)
        self.index.encoder = enc
        enc.encode.return_value = self.index.vectors[:2]
        client = TestClient(create_app(self.index, 8765), base_url=self.base)
        self.assertEqual(
            len(client.post("/encode", json={"text": "A"}).json()["vector"]), 768
        )
        self.assertAlmostEqual(
            client.post("/compare", json={"first": "A", "second": "B"}).json()[
                "cosine"
            ],
            float(np.dot(*enc.encode.return_value)),
        )
        self.assertEqual(
            client.post("/search", json={"text": "A"}).json()["hits"][0]["row"], 0
        )

    def test_local(self):
        for headers in ({"Host": "other.invalid"}, {"Origin": "https://other.invalid"}):
            self.assertEqual(self.client.get("/", headers=headers).status_code, 403)
        page = self.client.get("/")
        self.assertIn("nonce=", page.text)
        self.assertIn("script-src 'nonce-", page.headers["content-security-policy"])
        self.assertEqual(page.headers["cache-control"], "no-store")

    def test_container(self):
        password = "a" * 32
        with self.assertRaises(ValueError):
            create_app(self.index, 8765, "")
        client = TestClient(create_app(self.index, 8765, password), base_url=self.base)
        self.assertEqual(client.get("/info").status_code, 401)
        self.assertEqual(
            client.get("/info", auth=("letzembed", password)).status_code, 200
        )
