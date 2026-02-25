"""Tests for src/db.py — database operations."""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.db import (
    get_chat_list,
    get_checkpoint,
    get_context_messages,
    get_message,
    get_messages_by_ids,
    get_stats,
    init_db,
    insert_message,
    insert_vector,
    insert_vectors_batch,
    save_checkpoint,
    search_fts,
    search_knn,
)


@pytest.fixture
def conn():
    """Create a fresh in-memory database for each test."""
    c = init_db(":memory:")
    yield c
    c.close()


def _make_msg(chat_id: int, msg_id: int, text: str, **kwargs) -> dict:
    """Helper to create a message dict."""
    return {
        "chat_id": chat_id,
        "msg_id": msg_id,
        "chat_name": kwargs.get("chat_name", "Test Chat"),
        "sender_id": kwargs.get("sender_id", 100),
        "sender_name": kwargs.get("sender_name", "Alice"),
        "text": text,
        "date": kwargs.get("date", int(time.time())),
        "reply_to_msg_id": kwargs.get("reply_to_msg_id"),
        "thread_id": kwargs.get("thread_id"),
    }


class TestInitDb:
    def test_creates_tables(self, conn):
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        names = {row[0] for row in tables}
        assert "messages" in names
        assert "sync_state" in names

    def test_wal_mode(self, conn):
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        # In-memory DBs report "memory"; WAL is set for file-based DBs
        assert mode in ("wal", "memory")

    def test_fts_table_exists(self, conn):
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%fts%'"
        ).fetchall()
        assert len(tables) > 0

    def test_vec_table_exists(self, conn):
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_messages'"
        ).fetchall()
        assert len(tables) == 1


class TestInsertRetrieve:
    def test_insert_and_get(self, conn):
        msg = _make_msg(123, 1, "Hello world")
        rowid = insert_message(conn, msg)
        result = get_message(conn, rowid)
        assert result is not None
        assert result["text"] == "Hello world"
        assert result["chat_id"] == 123
        assert result["msg_id"] == 1

    def test_duplicate_ignored(self, conn):
        msg = _make_msg(123, 1, "Hello")
        rowid1 = insert_message(conn, msg)
        rowid2 = insert_message(conn, msg)  # Should not raise
        assert rowid1 == rowid2
        count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        assert count == 1

    def test_get_messages_by_ids(self, conn):
        rowids = []
        for i in range(1, 4):
            rowid = insert_message(conn, _make_msg(123, i, f"Message {i}"))
            rowids.append(rowid)
        results = get_messages_by_ids(conn, rowids)
        assert len(results) == 3
        # Order should match input
        for r, rid in zip(results, rowids):
            assert r["id"] == rid

    def test_get_messages_by_ids_empty(self, conn):
        assert get_messages_by_ids(conn, []) == []

    def test_get_nonexistent_message(self, conn):
        assert get_message(conn, 999999) is None


class TestFtsSearch:
    def test_basic_search(self, conn):
        r1 = insert_message(conn, _make_msg(1, 1, "Python programming language"))
        insert_message(conn, _make_msg(1, 2, "JavaScript framework"))
        r3 = insert_message(conn, _make_msg(1, 3, "Python web development"))

        results = search_fts(conn, "Python")
        ids = [r[0] for r in results]
        assert r1 in ids
        assert r3 in ids

    def test_fts_with_chat_filter(self, conn):
        r1 = insert_message(conn, _make_msg(1, 1, "Python chat one"))
        r2 = insert_message(conn, _make_msg(2, 1, "Python chat two"))

        results = search_fts(conn, "Python", chat_id=1)
        ids = [r[0] for r in results]
        assert r1 in ids
        assert r2 not in ids

    def test_fts_with_date_filter(self, conn):
        r1 = insert_message(conn, _make_msg(1, 1, "Early message", date=1000))
        r2 = insert_message(conn, _make_msg(1, 2, "Late message", date=2000))

        results = search_fts(conn, "message", date_from=1500)
        ids = [r[0] for r in results]
        assert r2 in ids
        assert r1 not in ids

    def test_fts_special_chars(self, conn):
        insert_message(conn, _make_msg(1, 1, "test (with) special* chars:"))
        results = search_fts(conn, "(with) special* chars:")
        assert len(results) > 0

    def test_fts_empty_results(self, conn):
        insert_message(conn, _make_msg(1, 1, "Hello world"))
        results = search_fts(conn, "nonexistentword12345")
        assert len(results) == 0


class TestKnnSearch:
    def test_basic_knn(self, conn):
        rng = np.random.RandomState(42)
        rowids = []
        for i in range(1, 6):
            vec = rng.randn(384).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            rowid = insert_message(conn, _make_msg(1, i, f"Message {i}"))
            insert_vector(conn, rowid, vec)
            rowids.append(rowid)

        query_vec = rng.randn(384).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        results = search_knn(conn, query_vec, k=3)
        assert len(results) == 3
        # Results should have (message_id, distance)
        for msg_id, dist in results:
            assert isinstance(msg_id, int)
            assert isinstance(dist, float)

    def test_knn_returns_nearest(self, conn):
        # Insert a known vector and search for it
        target = np.ones(384, dtype=np.float32)
        target = target / np.linalg.norm(target)

        r1 = insert_message(conn, _make_msg(1, 1, "Target"))
        insert_vector(conn, r1, target)

        # Insert a different vector
        other = -np.ones(384, dtype=np.float32)
        other = other / np.linalg.norm(other)
        r2 = insert_message(conn, _make_msg(1, 2, "Other"))
        insert_vector(conn, r2, other)

        results = search_knn(conn, target, k=2)
        assert results[0][0] == r1  # Target should be nearest


class TestVectorBatch:
    def test_insert_vectors_batch(self, conn):
        rowids = []
        for i in range(1, 4):
            rowid = insert_message(conn, _make_msg(1, i, f"Msg {i}"))
            rowids.append(rowid)

        rng = np.random.RandomState(42)
        embeddings = rng.randn(3, 384).astype(np.float32)
        insert_vectors_batch(conn, rowids, embeddings)

        vec_count = conn.execute("SELECT COUNT(*) FROM vec_messages").fetchone()[0]
        assert vec_count == 3


class TestCheckpoint:
    def test_initial_checkpoint(self, conn):
        assert get_checkpoint(conn, 123) == 0

    def test_save_and_get_checkpoint(self, conn):
        save_checkpoint(conn, 123, 456)
        assert get_checkpoint(conn, 123) == 456

    def test_update_checkpoint(self, conn):
        save_checkpoint(conn, 123, 100)
        save_checkpoint(conn, 123, 200)
        assert get_checkpoint(conn, 123) == 200


class TestContextWindow:
    def test_context_messages(self, conn):
        target_msg_id = 100
        for i in range(90, 120):
            insert_message(conn, _make_msg(1, i, f"Message {i}", date=1000 + i))

        # Get the rowid for msg_id=100
        row = conn.execute(
            "SELECT id FROM messages WHERE chat_id = 1 AND msg_id = ?", (target_msg_id,)
        ).fetchone()
        rowid = row[0]

        context = get_context_messages(conn, rowid, window=5)
        assert len(context) > 0
        # Should include messages around the target
        msg_ids = [m["msg_id"] for m in context]
        assert target_msg_id in msg_ids

    def test_context_nonexistent(self, conn):
        result = get_context_messages(conn, 999999)
        assert result == []

    def test_context_includes_replies(self, conn):
        insert_message(conn, _make_msg(1, 100, "Parent message", date=1000))
        insert_message(
            conn,
            _make_msg(1, 200, "Reply message", date=2000, reply_to_msg_id=100),
        )

        parent_row = conn.execute(
            "SELECT id FROM messages WHERE chat_id = 1 AND msg_id = 100"
        ).fetchone()
        parent_rowid = parent_row[0]

        context = get_context_messages(conn, parent_rowid, window=5)
        msg_ids = [m["msg_id"] for m in context]
        assert 200 in msg_ids


class TestChatListAndStats:
    def test_chat_list(self, conn):
        insert_message(conn, _make_msg(1, 1, "Hello", chat_name="Chat A"))
        insert_message(conn, _make_msg(1, 2, "World", chat_name="Chat A"))
        insert_message(conn, _make_msg(2, 1, "Foo", chat_name="Chat B"))

        chats = get_chat_list(conn)
        assert len(chats) == 2
        names = {c["chat_name"] for c in chats}
        assert "Chat A" in names
        assert "Chat B" in names

    def test_stats(self, conn):
        insert_message(conn, _make_msg(1, 1, "Hello"))
        insert_message(conn, _make_msg(1, 2, "World"))

        stats = get_stats(conn)
        assert stats["total_messages"] == 2
        assert stats["total_vectors"] == 0  # No vectors inserted
