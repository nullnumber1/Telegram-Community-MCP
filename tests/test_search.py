"""Tests for src/search.py — hybrid search with RRF fusion."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.db import init_db, insert_message, insert_vector
from src.search import (
    _rrf_fuse,
    format_results,
    hybrid_search,
)


@pytest.fixture
def conn():
    c = init_db(":memory:")
    yield c
    c.close()


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.embed.return_value = np.random.randn(1, 384).astype(np.float32)
    return embedder


def _insert_test_data(conn, n=10):
    """Insert test messages with vectors."""
    rng = np.random.RandomState(42)
    for i in range(1, n + 1):
        rowid = insert_message(
            conn,
            {
                "chat_id": 1,
                "msg_id": i,
                "chat_name": "Test Chat",
                "sender_id": 100,
                "sender_name": "Alice",
                "text": f"Test message number {i} about various topics",
                "date": 1700000000 + i * 100,
                "reply_to_msg_id": None,
                "thread_id": None,
            },
        )
        vec = rng.randn(384).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        insert_vector(conn, rowid, vec)


class TestRrfFusion:
    def test_basic_fusion(self):
        fts = [(1, -0.5), (2, -0.3), (3, -0.1)]
        knn = [(2, 0.1), (4, 0.2), (1, 0.3)]

        result = _rrf_fuse(fts, knn)
        result_dict = dict(result)

        # IDs 1 and 2 should have higher scores (present in both)
        assert result_dict[1] > result_dict[3]
        assert result_dict[2] > result_dict[4]

    def test_no_overlap(self):
        fts = [(1, -0.5), (2, -0.3)]
        knn = [(3, 0.1), (4, 0.2)]

        result = _rrf_fuse(fts, knn)
        assert len(result) == 4

    def test_deduplication(self):
        fts = [(1, -0.5)]
        knn = [(1, 0.1)]

        result = _rrf_fuse(fts, knn)
        # Should have only one entry for ID 1
        ids = [r[0] for r in result]
        assert ids.count(1) == 1

    def test_empty_inputs(self):
        assert _rrf_fuse([], []) == []
        result = _rrf_fuse([(1, -0.5)], [])
        assert len(result) == 1

    def test_rrf_scores_are_correct(self):
        fts = [(1, -0.5)]
        knn = [(1, 0.1)]

        result = _rrf_fuse(fts, knn)
        expected_score = 1 / 60 + 1 / 60  # Both at rank 0
        assert abs(result[0][1] - expected_score) < 1e-10


class TestHybridSearch:
    def test_fts_mode(self, conn, mock_embedder):
        _insert_test_data(conn)
        result = hybrid_search(conn, mock_embedder, "message number 1", mode="fts")
        assert "message" in result.lower() or "No results" in result

    def test_semantic_mode(self, conn, mock_embedder):
        _insert_test_data(conn)
        result = hybrid_search(conn, mock_embedder, "test", mode="semantic")
        assert isinstance(result, str)

    def test_hybrid_mode(self, conn, mock_embedder):
        _insert_test_data(conn)
        result = hybrid_search(conn, mock_embedder, "test message", mode="hybrid")
        assert isinstance(result, str)

    def test_empty_db(self, conn, mock_embedder):
        result = hybrid_search(conn, mock_embedder, "anything")
        assert "No results" in result

    def test_with_chat_filter(self, conn, mock_embedder):
        _insert_test_data(conn)
        # Insert messages in a different chat
        rowid = insert_message(
            conn,
            {
                "chat_id": 2,
                "msg_id": 1,
                "chat_name": "Other Chat",
                "sender_id": 200,
                "sender_name": "Bob",
                "text": "Unique message in other chat",
                "date": int(time.time()),
                "reply_to_msg_id": None,
                "thread_id": None,
            },
        )
        rng = np.random.RandomState(99)
        vec = rng.randn(384).astype(np.float32)
        insert_vector(conn, rowid, vec)

        result = hybrid_search(conn, mock_embedder, "message", mode="fts", chat_id=2)
        assert isinstance(result, str)

    def test_with_date_filter(self, conn, mock_embedder):
        _insert_test_data(conn)
        result = hybrid_search(
            conn,
            mock_embedder,
            "message",
            mode="fts",
            date_from="2023-11-15",
            date_to="2023-11-16",
        )
        assert isinstance(result, str)

    def test_limit_respected(self, conn, mock_embedder):
        _insert_test_data(conn, n=20)
        result = hybrid_search(conn, mock_embedder, "message", mode="fts", limit=3)
        # Count result blocks
        blocks = [line for line in result.split("\n") if line.startswith("[")]
        assert len(blocks) <= 3


class TestFormatResults:
    def test_empty(self):
        assert format_results([]) == "No results found."

    def test_formatting(self):
        messages = [
            {
                "id": 42,
                "date": 1700000000,
                "chat_name": "Test",
                "sender_name": "Alice",
                "text": "Hello world",
            }
        ]
        result = format_results(messages)
        assert "[1]" in result
        assert "Alice" in result
        assert "Hello world" in result
        assert "Test" in result
        assert "id: 42" in result

    def test_truncation(self):
        messages = [
            {
                "id": 1,
                "date": 1700000000,
                "chat_name": "Test",
                "sender_name": "Alice",
                "text": "x" * 1000,
            }
        ]
        result = format_results(messages)
        assert "..." in result
