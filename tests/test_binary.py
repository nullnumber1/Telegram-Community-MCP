"""Tests for binary-quantized vector search (Hamming coarse + fp32 rerank)."""

from __future__ import annotations

import numpy as np
import pytest

from src.db import (
    binary_index_ready,
    build_binary_index,
    init_db,
    insert_message,
    insert_vector,
    insert_vectors_batch,
    search_knn,
    search_knn_binary,
)
from src.search import hybrid_search


@pytest.fixture
def conn():
    c = init_db(":memory:")
    yield c
    c.close()


def _unit(vec: np.ndarray) -> np.ndarray:
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _msg(conn, msg_id, text="msg"):
    return insert_message(
        conn,
        {
            "chat_id": 1,
            "msg_id": msg_id,
            "chat_name": "Test Chat",
            "sender_id": 1,
            "sender_name": "Alice",
            "text": text,
            "date": 1700000000 + msg_id,
            "reply_to_msg_id": None,
            "thread_id": None,
        },
    )


class TestSchema:
    def test_bin_table_created(self, conn):
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_messages_bin'"
        ).fetchone()
        assert row is not None

    def test_empty_index_not_ready(self, conn):
        assert binary_index_ready(conn) is False


class TestDualWrite:
    def test_insert_vector_writes_both(self, conn):
        rid = _msg(conn, 1)
        insert_vector(conn, rid, _unit(np.random.randn(384)))
        assert conn.execute("SELECT COUNT(*) FROM vec_messages").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM vec_messages_bin").fetchone()[0] == 1
        assert binary_index_ready(conn) is True

    def test_bin_vector_is_48_bytes(self, conn):
        rid = _msg(conn, 1)
        insert_vector(conn, rid, _unit(np.random.randn(384)))
        blob = conn.execute(
            "SELECT embedding FROM vec_messages_bin WHERE message_id=?", (rid,)
        ).fetchone()[0]
        assert len(blob) == 48  # 384 bits / 8

    def test_batch_writes_both(self, conn):
        ids = [_msg(conn, i) for i in range(1, 6)]
        embs = np.array([_unit(np.random.randn(384)) for _ in ids])
        insert_vectors_batch(conn, ids, embs)
        assert conn.execute("SELECT COUNT(*) FROM vec_messages").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM vec_messages_bin").fetchone()[0] == 5


class TestBuildBinaryIndex:
    def test_build_from_fp32_only(self, conn):
        # Simulate a legacy DB: fp32 present, binary empty
        ids = [_msg(conn, i) for i in range(1, 11)]
        rng = np.random.RandomState(0)
        for rid in ids:
            vec_data = _unit(rng.randn(384))
            # write fp32 directly, bypassing the dual-write mirror
            from sqlite_vec import serialize_float32

            conn.execute(
                "INSERT INTO vec_messages(message_id, embedding) VALUES (?, ?)",
                (rid, serialize_float32(vec_data.tolist())),
            )
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM vec_messages_bin").fetchone()[0] == 0

        n = build_binary_index(conn)
        assert n == 10
        assert conn.execute("SELECT COUNT(*) FROM vec_messages_bin").fetchone()[0] == 10

    def test_build_is_idempotent(self, conn):
        ids = [_msg(conn, i) for i in range(1, 6)]
        embs = np.array([_unit(np.random.randn(384)) for _ in ids])
        insert_vectors_batch(conn, ids, embs)
        assert build_binary_index(conn) == 5
        assert build_binary_index(conn) == 5  # rerun → no duplicates


class TestBinarySearchAccuracy:
    def test_finds_exact_nearest(self, conn):
        # One clear target + many random distractors; rerank must return the target first.
        rng = np.random.RandomState(42)
        target = _unit(np.ones(384))
        rid_target = _msg(conn, 1, "target")
        insert_vector(conn, rid_target, target)

        for i in range(2, 60):
            insert_vector(conn, _msg(conn, i, f"noise {i}"), _unit(rng.randn(384)))

        # Query close to the target
        query = _unit(np.ones(384) + rng.randn(384) * 0.01)
        results = search_knn_binary(conn, query, k=5, rerank_k=40)
        assert results, "binary search returned nothing"
        assert results[0][0] == rid_target

    def test_matches_fp32_top1(self, conn):
        # Binary+rerank top-1 should match brute-force fp32 top-1.
        rng = np.random.RandomState(7)
        ids = [_msg(conn, i) for i in range(1, 80)]
        embs = np.array([_unit(rng.randn(384)) for _ in ids])
        insert_vectors_batch(conn, ids, embs)

        query = _unit(rng.randn(384))
        fp32_top = search_knn(conn, query, k=1)[0][0]
        bin_top = search_knn_binary(conn, query, k=1, rerank_k=60)[0][0]
        assert bin_top == fp32_top

    def test_empty_index_returns_empty(self, conn):
        _msg(conn, 1)  # message but no vectors
        assert search_knn_binary(conn, _unit(np.random.randn(384)), k=5) == []


class TestHybridUsesBinary:
    def test_hybrid_runs_with_binary_index(self, conn):
        from unittest.mock import MagicMock

        ids = [_msg(conn, i, f"message {i} about topics") for i in range(1, 20)]
        rng = np.random.RandomState(1)
        embs = np.array([_unit(rng.randn(384)) for _ in ids])
        insert_vectors_batch(conn, ids, embs)

        emb = MagicMock()
        emb.embed.return_value = _unit(rng.randn(384)).reshape(1, 384)

        assert binary_index_ready(conn) is True
        out = hybrid_search(conn, emb, "message topics", mode="semantic")
        assert isinstance(out, str)
        assert out != "No results found."

    def test_hybrid_fallback_without_binary(self, conn):
        # fp32 present but binary empty → must fall back, not crash
        from unittest.mock import MagicMock

        from sqlite_vec import serialize_float32

        rng = np.random.RandomState(2)
        for i in range(1, 10):
            rid = _msg(conn, i, f"text {i}")
            conn.execute(
                "INSERT INTO vec_messages(message_id, embedding) VALUES (?, ?)",
                (rid, serialize_float32(_unit(rng.randn(384)).tolist())),
            )
        conn.commit()
        assert binary_index_ready(conn) is False

        emb = MagicMock()
        emb.embed.return_value = _unit(rng.randn(384)).reshape(1, 384)
        out = hybrid_search(conn, emb, "text", mode="semantic")
        assert isinstance(out, str)
