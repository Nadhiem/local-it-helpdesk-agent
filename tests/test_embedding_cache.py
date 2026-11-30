from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from embedding_cache import cached_embeddings


class EmbeddingCacheTests(unittest.TestCase):
    def test_reuses_cached_vectors_and_preserves_input_order(self) -> None:
        cache_path = Path(tempfile.mkdtemp()) / "cache.sqlite3"
        with patch("embedding_cache.embed_texts", return_value=[[1.0, 0.0], [0.0, 1.0]]) as embed_mock:
            first = cached_embeddings(["alpha", "beta"], cache_path=cache_path)
            second = cached_embeddings(["beta", "alpha"], cache_path=cache_path)

        self.assertEqual(first, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(second, [[0.0, 1.0], [1.0, 0.0]])
        embed_mock.assert_called_once_with(["alpha", "beta"], model="embeddinggemma")


if __name__ == "__main__":
    unittest.main()
