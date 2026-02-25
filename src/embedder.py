"""Embedder module: lazy-loading SentenceTransformer wrapper."""

from __future__ import annotations

import os

import numpy as np

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384


class Embedder:
    """Lazy-loading wrapper around SentenceTransformer."""

    def __init__(
        self,
        device: str | None = None,
        batch_size: int | None = None,
    ):
        self._model = None
        self._device = device or os.environ.get("EMBED_DEVICE", "cpu")
        self._batch_size = batch_size or int(os.environ.get("EMBED_BATCH_SIZE", "64"))

    def _load_model(self):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(MODEL_NAME, device=self._device)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts. Returns ndarray of shape (n, 384)."""
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        if self._model is None:
            self._load_model()
        return self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
