"""Hybrid search module: FTS5 + KNN + RRF fusion."""

from __future__ import annotations

import sqlite3
from datetime import datetime

from src.db import (
    binary_index_ready,
    get_messages_by_ids,
    search_fts,
    search_knn,
    search_knn_binary,
)
from src.embedder import Embedder


def _rrf_fuse(
    fts_results: list[tuple[int, float]],
    knn_results: list[tuple[int, float]],
    k_constant: int = 60,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: combine two ranked lists.

    Returns list of (message_id, rrf_score) sorted by score descending.
    """
    scores: dict[int, float] = {}

    for rank, (msg_id, _) in enumerate(fts_results):
        scores[msg_id] = scores.get(msg_id, 0.0) + 1.0 / (k_constant + rank)

    for rank, (msg_id, _) in enumerate(knn_results):
        scores[msg_id] = scores.get(msg_id, 0.0) + 1.0 / (k_constant + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _iso_to_timestamp(iso_date: str | None) -> int | None:
    """Convert ISO date string to unix timestamp."""
    if not iso_date:
        return None
    try:
        dt = datetime.fromisoformat(iso_date)
        return int(dt.timestamp())
    except ValueError:
        return None


def _filter_by_criteria(
    results: list[tuple[int, float]],
    conn: sqlite3.Connection,
    chat_id: int | None = None,
    date_from: int | None = None,
    date_to: int | None = None,
) -> list[tuple[int, float]]:
    """Post-hoc filter results by chat_id and/or date range."""
    if chat_id is None and date_from is None and date_to is None:
        return results

    if not results:
        return results

    ids = [r[0] for r in results]
    placeholders = ",".join("?" for _ in ids)

    conditions = [f"id IN ({placeholders})"]
    params: list = list(ids)

    if chat_id is not None:
        conditions.append("chat_id = ?")
        params.append(chat_id)
    if date_from is not None:
        conditions.append("date >= ?")
        params.append(date_from)
    if date_to is not None:
        conditions.append("date <= ?")
        params.append(date_to)

    where = " AND ".join(conditions)
    rows = conn.execute(f"SELECT id FROM messages WHERE {where}", params).fetchall()
    valid_ids = {row[0] for row in rows}

    return [(msg_id, score) for msg_id, score in results if msg_id in valid_ids]


def format_results(messages: list[dict]) -> str:
    """Format search results into human-readable text."""
    if not messages:
        return "No results found."

    lines = []
    for i, msg in enumerate(messages, 1):
        date_str = datetime.fromtimestamp(msg["date"]).strftime("%Y-%m-%d %H:%M")
        sender = msg.get("sender_name") or "Unknown"
        chat = msg.get("chat_name") or "Unknown"
        text = msg["text"]
        # Truncate long messages
        if len(text) > 500:
            text = text[:500] + "..."
        msg_id = msg.get("id", "")
        lines.append(f"[{i}] {date_str} | Chat: {chat} | {sender} (id: {msg_id})")
        lines.append(text)
        lines.append("---")
    return "\n".join(lines)


def hybrid_search(
    conn: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    limit: int = 15,
    mode: str = "hybrid",
    chat_id: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> str:
    """Execute hybrid search and return formatted results.

    Args:
        conn: Database connection.
        embedder: Embedder instance.
        query: Search query text.
        limit: Max results to return.
        mode: "fts", "semantic", or "hybrid".
        chat_id: Optional chat filter.
        date_from: Optional ISO date string for start range.
        date_to: Optional ISO date string for end range.

    Returns:
        Formatted string with search results.
    """
    ts_from = _iso_to_timestamp(date_from)
    ts_to = _iso_to_timestamp(date_to)

    fts_results: list[tuple[int, float]] = []
    knn_results: list[tuple[int, float]] = []

    # FTS search (can filter in-query)
    if mode in ("fts", "hybrid"):
        fts_results = search_fts(
            conn, query, limit=30, chat_id=chat_id, date_from=ts_from, date_to=ts_to
        )

    # KNN search (post-hoc filtering only)
    if mode in ("semantic", "hybrid"):
        # Fetch more results when filtering to compensate for post-hoc filtering
        k = 60 if (chat_id is not None or ts_from is not None or ts_to is not None) else 30
        query_embedding = embedder.embed([query])[0]
        if binary_index_ready(conn):
            # Fast path: binary coarse KNN + fp32 rerank (oversample for recall)
            knn_results = search_knn_binary(conn, query_embedding, k=k, rerank_k=max(256, k * 4))
        else:
            # Fallback for DBs not yet reindexed: fp32 brute-force
            knn_results = search_knn(conn, query_embedding, k=k)
        # Post-hoc filtering for KNN
        knn_results = _filter_by_criteria(knn_results, conn, chat_id, ts_from, ts_to)

    # Combine results
    if mode == "fts":
        ranked = [(msg_id, 1.0 / (60 + rank)) for rank, (msg_id, _) in enumerate(fts_results)]
    elif mode == "semantic":
        ranked = [(msg_id, 1.0 / (60 + rank)) for rank, (msg_id, _) in enumerate(knn_results)]
    else:
        ranked = _rrf_fuse(fts_results, knn_results)

    # Take top results
    top_ids = [msg_id for msg_id, _ in ranked[:limit]]

    if not top_ids:
        return "No results found."

    messages = get_messages_by_ids(conn, top_ids)
    return format_results(messages)
