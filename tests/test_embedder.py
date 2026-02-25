"""Tests for src/embedder.py — embedding generation."""

from __future__ import annotations

import numpy as np
import pytest

from src.embedder import EMBEDDING_DIM, Embedder


@pytest.fixture
def embedder():
    return Embedder(device="cpu", batch_size=32)


class TestEmbedder:
    def test_empty_input(self, embedder):
        result = embedder.embed([])
        assert result.shape == (0, EMBEDDING_DIM)

    @pytest.mark.slow
    def test_shape(self, embedder):
        result = embedder.embed(["Hello world", "Test sentence"])
        assert result.shape == (2, EMBEDDING_DIM)
        assert result.dtype == np.float32

    @pytest.mark.slow
    def test_normalization(self, embedder):
        result = embedder.embed(["Test normalization"])
        norm = np.linalg.norm(result[0])
        assert abs(norm - 1.0) < 0.01

    @pytest.mark.slow
    def test_single_text(self, embedder):
        result = embedder.embed(["Single text"])
        assert result.shape == (1, EMBEDDING_DIM)

    @pytest.mark.slow
    def test_batch(self, embedder):
        texts = [f"Sentence {i}" for i in range(10)]
        result = embedder.embed(texts)
        assert result.shape == (10, EMBEDDING_DIM)

    def test_lazy_loading(self):
        """Model should not be loaded until embed() is called."""
        emb = Embedder(device="cpu")
        assert emb._model is None

    @pytest.mark.slow
    def test_model_loaded_after_embed(self, embedder):
        embedder.embed(["trigger load"])
        assert embedder._model is not None
