"""Database module: SQLite + FTS5 + sqlite-vec for message storage and search."""

from __future__ import annotations

import os
import re
import sqlite3
import time

import numpy as np
import sqlite_vec
from sqlite_vec import serialize_float32


def init_db(db_path: str | None = None) -> sqlite3.Connection:
    """Initialize database with all tables, triggers, and extensions.

    Args:
        db_path: Path to SQLite file. None or ":memory:" for in-memory DB.
    """
    if db_path and db_path != ":memory:":
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

    conn = sqlite3.connect(db_path or ":memory:")
    conn.row_factory = sqlite3.Row

    # WAL mode for concurrent reads during writes
    conn.execute("PRAGMA journal_mode=WAL")

    # Load sqlite-vec extension
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    # Create tables in order
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id              INTEGER PRIMARY KEY,
            chat_id         INTEGER NOT NULL,
            msg_id          INTEGER NOT NULL,
            chat_name       TEXT NOT NULL,
            sender_id       INTEGER,
            sender_name     TEXT,
            text            TEXT NOT NULL,
            date            INTEGER NOT NULL,
            reply_to_msg_id INTEGER,
            thread_id       INTEGER,
            UNIQUE(chat_id, msg_id)
        )
    """)

    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
            text,
            chat_name,
            sender_name,
            content='messages',
            content_rowid='id',
            tokenize='unicode61'
        )
    """)

    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
            INSERT INTO messages_fts(rowid, text, chat_name, sender_name)
            VALUES (new.id, new.text, new.chat_name, new.sender_name);
        END
    """)

    # sqlite-vec virtual table — no IF NOT EXISTS support, check manually
    existing = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_messages'"
    ).fetchone()
    if not existing:
        conn.execute("""
            CREATE VIRTUAL TABLE vec_messages USING vec0(
                message_id INTEGER PRIMARY KEY,
                embedding  float[384]
            )
        """)

    # Binary-quantized mirror of vec_messages for fast coarse KNN (Hamming distance).
    # ~32x smaller than fp32 → fits in page cache, kills the cold-scan latency.
    # Exact ranking is recovered by reranking candidates against fp32 (see search_knn_binary).
    existing_bin = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_messages_bin'"
    ).fetchone()
    if not existing_bin:
        conn.execute("""
            CREATE VIRTUAL TABLE vec_messages_bin USING vec0(
                message_id INTEGER PRIMARY KEY,
                embedding  bit[384]
            )
        """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sync_state (
            chat_id     INTEGER PRIMARY KEY,
            last_msg_id INTEGER NOT NULL DEFAULT 0,
            updated_at  INTEGER NOT NULL
        )
    """)

    conn.commit()
    return conn


def insert_message(conn: sqlite3.Connection, msg: dict) -> int:
    """Insert a message into the messages table. Ignores duplicates.

    Returns the auto-generated rowid (whether newly inserted or existing).
    """
    conn.execute(
        """
        INSERT OR IGNORE INTO messages
            (chat_id, msg_id, chat_name, sender_id, sender_name,
             text, date, reply_to_msg_id, thread_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            msg["chat_id"],
            msg["msg_id"],
            msg["chat_name"],
            msg.get("sender_id"),
            msg.get("sender_name"),
            msg["text"],
            msg["date"],
            msg.get("reply_to_msg_id"),
            msg.get("thread_id"),
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM messages WHERE chat_id = ? AND msg_id = ?",
        (msg["chat_id"], msg["msg_id"]),
    ).fetchone()
    return row[0]


def insert_messages_batch(conn: sqlite3.Connection, messages: list[dict]) -> None:
    """Insert multiple messages in a single transaction."""
    conn.executemany(
        """
        INSERT OR IGNORE INTO messages
            (chat_id, msg_id, chat_name, sender_id, sender_name,
             text, date, reply_to_msg_id, thread_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                m["chat_id"],
                m["msg_id"],
                m["chat_name"],
                m.get("sender_id"),
                m.get("sender_name"),
                m["text"],
                m["date"],
                m.get("reply_to_msg_id"),
                m.get("thread_id"),
            )
            for m in messages
        ],
    )
    conn.commit()


def insert_vector(conn: sqlite3.Connection, message_id: int, embedding: np.ndarray) -> None:
    """Insert a vector embedding for a message (fp32 + binary mirror)."""
    vec_data = serialize_float32(embedding.tolist())
    conn.execute(
        "INSERT OR REPLACE INTO vec_messages (message_id, embedding) VALUES (?, ?)",
        (message_id, vec_data),
    )
    conn.execute(
        "INSERT OR REPLACE INTO vec_messages_bin (message_id, embedding) "
        "VALUES (?, vec_quantize_binary(?))",
        (message_id, vec_data),
    )
    conn.commit()


def insert_vectors_batch(conn: sqlite3.Connection, ids: list[int], embeddings: np.ndarray) -> None:
    """Insert multiple vector embeddings in a single transaction (fp32 + binary mirror)."""
    rows = []
    for msg_id, emb in zip(ids, embeddings):
        vec_data = serialize_float32(emb.tolist())
        rows.append((msg_id, vec_data))
    conn.executemany(
        "INSERT OR REPLACE INTO vec_messages (message_id, embedding) VALUES (?, ?)",
        rows,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO vec_messages_bin (message_id, embedding) "
        "VALUES (?, vec_quantize_binary(?))",
        rows,
    )
    conn.commit()


def _escape_fts_query(query: str) -> str:
    """Escape special FTS5 characters by wrapping each token in double quotes."""
    # Remove characters that break FTS5 even inside quotes
    cleaned = re.sub(r'["\(\)\*\:]', " ", query)
    tokens = cleaned.split()
    if not tokens:
        return '""'
    return " ".join(f'"{token}"' for token in tokens)


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 30,
    chat_id: int | None = None,
    date_from: int | None = None,
    date_to: int | None = None,
) -> list[tuple[int, float]]:
    """Full-text search. Returns list of (message_id, rank) tuples."""
    escaped = _escape_fts_query(query)

    if chat_id is not None or date_from is not None or date_to is not None:
        # JOIN with messages table for filtering
        conditions = ["messages_fts MATCH ?"]
        params: list = [escaped]

        if chat_id is not None:
            conditions.append("m.chat_id = ?")
            params.append(chat_id)
        if date_from is not None:
            conditions.append("m.date >= ?")
            params.append(date_from)
        if date_to is not None:
            conditions.append("m.date <= ?")
            params.append(date_to)

        where = " AND ".join(conditions)
        sql = f"""
            SELECT messages_fts.rowid, messages_fts.rank
            FROM messages_fts
            JOIN messages m ON m.id = messages_fts.rowid
            WHERE {where}
            ORDER BY messages_fts.rank
            LIMIT ?
        """
        params.append(limit)
    else:
        sql = """
            SELECT rowid, rank
            FROM messages_fts
            WHERE messages_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """
        params = [escaped, limit]

    rows = conn.execute(sql, params).fetchall()
    return [(row[0], row[1]) for row in rows]


def search_knn(
    conn: sqlite3.Connection,
    embedding: np.ndarray,
    k: int = 30,
) -> list[tuple[int, float]]:
    """KNN vector search. Returns list of (message_id, distance) tuples.

    Note: k must be a literal in the SQL (sqlite-vec constraint).
    """
    vec_data = serialize_float32(embedding.tolist())
    # k must be a literal integer, not a bound parameter
    sql = f"""
        SELECT message_id, distance
        FROM vec_messages
        WHERE embedding MATCH ?
          AND k = {int(k)}
        ORDER BY distance
    """
    rows = conn.execute(sql, [vec_data]).fetchall()
    return [(row[0], row[1]) for row in rows]


def binary_index_ready(conn: sqlite3.Connection) -> bool:
    """True if the binary (bit) index exists and holds at least one vector."""
    try:
        row = conn.execute("SELECT message_id FROM vec_messages_bin LIMIT 1").fetchone()
        return row is not None
    except sqlite3.OperationalError:
        return False


def _rerank_fp32(
    conn: sqlite3.Connection,
    query_embedding: np.ndarray,
    candidate_ids: list[int],
    k: int,
) -> list[tuple[int, float]]:
    """Re-score binary candidates with exact fp32 cosine; return top-k (id, cos_distance).

    Embeddings are unit-normalized, so cosine similarity == dot product.

    Note: fp32 vectors are fetched via per-id point lookups, NOT a single
    ``IN (...)`` query — vec0 serves PK point lookups in ~µs but scans the whole
    table for an IN-list (≈14x slower in practice).
    """
    rows = []
    for mid in candidate_ids:
        r = conn.execute(
            "SELECT embedding FROM vec_messages WHERE message_id = ?", (mid,)
        ).fetchone()
        if r is not None:
            rows.append((mid, r[0]))
    if not rows:
        return []
    ids = [r[0] for r in rows]
    mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    q = np.asarray(query_embedding, dtype=np.float32)
    sims = mat @ q
    order = np.argsort(-sims)[:k]
    return [(ids[i], float(1.0 - sims[i])) for i in order]


def search_knn_binary(
    conn: sqlite3.Connection,
    embedding: np.ndarray,
    k: int = 30,
    rerank_k: int = 256,
) -> list[tuple[int, float]]:
    """Two-phase KNN: coarse Hamming over binary vectors, then exact fp32 rerank.

    Phase 1 scans the ~32x-smaller bit index (cache-resident) for ``rerank_k``
    candidates; phase 2 rescores them with fp32 cosine and keeps the top ``k``.
    Returns list of (message_id, cosine_distance), best first.
    """
    vec_data = serialize_float32(embedding.tolist())
    # k must be a literal integer (sqlite-vec constraint)
    sql = f"""
        SELECT message_id
        FROM vec_messages_bin
        WHERE embedding MATCH vec_quantize_binary(?)
          AND k = {int(rerank_k)}
        ORDER BY distance
    """
    candidates = [row[0] for row in conn.execute(sql, [vec_data]).fetchall()]
    if not candidates:
        return []
    return _rerank_fp32(conn, embedding, candidates, k)


def build_binary_index(conn: sqlite3.Connection) -> int:
    """(Re)build the binary index from existing fp32 vectors — no re-embedding.

    Pure local transform of vectors already on disk (sign of each dimension).
    Returns the number of binary vectors written.
    """
    conn.execute("DELETE FROM vec_messages_bin")
    conn.execute(
        "INSERT INTO vec_messages_bin(message_id, embedding) "
        "SELECT message_id, vec_quantize_binary(embedding) FROM vec_messages"
    )
    conn.commit()
    return conn.execute("SELECT COUNT(*) FROM vec_messages_bin").fetchone()[0]


def get_message(conn: sqlite3.Connection, message_id: int) -> dict | None:
    """Get a single message by ID."""
    row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
    if row is None:
        return None
    return dict(row)


def get_messages_by_ids(conn: sqlite3.Connection, ids: list[int]) -> list[dict]:
    """Get multiple messages by their IDs, preserving order."""
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(f"SELECT * FROM messages WHERE id IN ({placeholders})", ids).fetchall()
    msg_map = {row["id"]: dict(row) for row in rows}
    return [msg_map[mid] for mid in ids if mid in msg_map]


def get_context_messages(conn: sqlite3.Connection, message_id: int, window: int = 10) -> list[dict]:
    """Get surrounding context: window messages before/after + replies.

    Args:
        message_id: The auto-increment rowid from the messages table.
        window: Number of Telegram msg_ids before/after to include.
    """
    msg = get_message(conn, message_id)
    if msg is None:
        return []

    chat_id = msg["chat_id"]
    raw_msg_id = msg["msg_id"]

    # Messages in the same chat, within the msg_id window
    rows = conn.execute(
        """
        SELECT * FROM messages
        WHERE chat_id = ? AND msg_id BETWEEN ? AND ?
        ORDER BY date, msg_id
        """,
        (chat_id, raw_msg_id - window, raw_msg_id + window),
    ).fetchall()
    context = {row["id"]: dict(row) for row in rows}

    # Also fetch replies to this message (by raw Telegram msg_id)
    replies = conn.execute(
        "SELECT * FROM messages WHERE reply_to_msg_id = ? AND chat_id = ?",
        (raw_msg_id, chat_id),
    ).fetchall()
    for row in replies:
        context[row["id"]] = dict(row)

    # If the message itself is a reply, fetch the parent
    if msg.get("reply_to_msg_id"):
        parent_row = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? AND msg_id = ?",
            (chat_id, msg["reply_to_msg_id"]),
        ).fetchone()
        if parent_row:
            context[parent_row["id"]] = dict(parent_row)

    return sorted(context.values(), key=lambda m: (m["date"], m["id"]))


def get_checkpoint(conn: sqlite3.Connection, chat_id: int) -> int:
    """Get last synced message ID for a chat. Returns 0 if never synced."""
    row = conn.execute(
        "SELECT last_msg_id FROM sync_state WHERE chat_id = ?", (chat_id,)
    ).fetchone()
    return row[0] if row else 0


def save_checkpoint(conn: sqlite3.Connection, chat_id: int, msg_id: int) -> None:
    """Save sync checkpoint for a chat."""
    conn.execute(
        """
        INSERT INTO sync_state (chat_id, last_msg_id, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(chat_id) DO UPDATE SET
            last_msg_id = excluded.last_msg_id,
            updated_at = excluded.updated_at
        """,
        (chat_id, msg_id, int(time.time())),
    )
    conn.commit()


def get_chat_list(conn: sqlite3.Connection) -> list[dict]:
    """Get list of indexed chats with message counts."""
    rows = conn.execute("""
        SELECT
            m.chat_id,
            m.chat_name,
            COUNT(*) as message_count,
            MIN(m.date) as first_message,
            MAX(m.date) as last_message,
            s.last_msg_id,
            s.updated_at
        FROM messages m
        LEFT JOIN sync_state s ON s.chat_id = m.chat_id
        GROUP BY m.chat_id
        ORDER BY message_count DESC
    """).fetchall()
    return [dict(row) for row in rows]


def get_stats(conn: sqlite3.Connection) -> dict:
    """Get database statistics."""
    total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    vec_count = conn.execute("SELECT COUNT(*) FROM vec_messages").fetchone()[0]
    chats = get_chat_list(conn)

    # DB file size
    db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    db_size = os.path.getsize(db_path) if db_path and os.path.exists(db_path) else 0

    return {
        "total_messages": total,
        "total_vectors": vec_count,
        "chats": chats,
        "db_size_mb": round(db_size / (1024 * 1024), 2),
    }
