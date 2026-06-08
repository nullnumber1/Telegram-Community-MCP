"""Read-only performance benchmark for the search stack against the live DB.

Measures the real code paths: query embedding (CPU), FTS5, brute-force KNN
(sqlite-vec), and full hybrid (embed + FTS + KNN + RRF). Safe to run while the
MCP server / cron sync are active — opens its own read-only connection (WAL).

Run from the project root:  uv run python scripts/bench_search.py
"""

from __future__ import annotations

import os
import statistics
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import sqlite3

import sqlite_vec

from src.embedder import Embedder
from src.search import hybrid_search

DB = os.environ.get("DB_PATH", os.path.join(PROJECT_ROOT, "data/db.sqlite"))

# Generic multilingual queries (RU + EN). Content does not affect latency —
# it only needs to exercise the embed + FTS + KNN path.
QUERIES = [
    "how to reset a password",
    "configure automatic backups",
    "налоговая отчётность для бизнеса",
    "оформление документов и переезд",
    "удалённая работа и вакансии",
    "international money transfer",
]
REPS = 4


def pctl(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def fmt(times):
    ms = [t * 1000 for t in times]
    return (
        f"min={min(ms):7.0f}  med={statistics.median(ms):7.0f}  "
        f"p95={pctl(ms, 0.95):7.0f}  max={max(ms):7.0f}   (n={len(ms)})"
    )


def open_ro(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def main():
    from src.db import binary_index_ready, search_fts, search_knn, search_knn_binary

    print("=" * 68)
    print("Telegram Community Search — performance benchmark")
    print("=" * 68)
    print(f"DB: {DB}  size={os.path.getsize(DB) / 1048576:.0f} MB")

    conn = open_ro(DB)
    nmsg = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    nvec = conn.execute("SELECT COUNT(*) FROM vec_messages").fetchone()[0]
    has_bin = binary_index_ready(conn)
    nbin = conn.execute("SELECT COUNT(*) FROM vec_messages_bin").fetchone()[0] if has_bin else 0
    print(f"messages={nmsg:,}  fp32_vectors={nvec:,}  binary_vectors={nbin:,}")

    # Pick a chat for the per-chat filter benchmark from the DB (no hardcoded IDs)
    row = conn.execute(
        "SELECT chat_id FROM messages GROUP BY chat_id ORDER BY COUNT(*) DESC LIMIT 1"
    ).fetchone()
    filter_chat = row[0] if row else None

    # 1) model load (cold) — first encode triggers lazy load
    t0 = time.perf_counter()
    emb = Embedder()
    emb.embed(["прогрев"])
    print(f"\n[model load + first embed]   {(time.perf_counter() - t0):.2f} s  (one-time at start)")

    # 2) single-query embedding latency (warm)
    te = []
    for q in QUERIES * 3:
        t = time.perf_counter()
        emb.embed([q])
        te.append(time.perf_counter() - t)
    print(f"[embed 1 query]        ms  {fmt(te)}")

    # cold first queries (single shot each, before that path's cache is warm)
    qv0 = emb.embed([QUERIES[0]])[0]
    cold_bin = None
    if has_bin:
        t = time.perf_counter()
        search_knn_binary(conn, qv0, k=30, rerank_k=256)
        cold_bin = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    search_knn(conn, qv0, k=30)
    cold_knn = (time.perf_counter() - t) * 1000
    search_fts(conn, QUERIES[0], limit=30)  # warm caches

    fts, knn30, bknn30, hyb, hyb_filt = [], [], [], [], []
    for q in QUERIES:
        qv = emb.embed([q])[0]
        for _ in range(REPS):
            t = time.perf_counter()
            search_fts(conn, q, limit=30)
            fts.append(time.perf_counter() - t)

            t = time.perf_counter()
            search_knn(conn, qv, k=30)
            knn30.append(time.perf_counter() - t)

            if has_bin:
                t = time.perf_counter()
                search_knn_binary(conn, qv, k=30, rerank_k=256)
                bknn30.append(time.perf_counter() - t)

    # full end-to-end via the real entry point (uses binary path when available)
    for q in QUERIES:
        for _ in range(REPS):
            t = time.perf_counter()
            hybrid_search(conn, emb, q, limit=15, mode="hybrid")
            hyb.append(time.perf_counter() - t)

            if filter_chat is not None:
                t = time.perf_counter()
                hybrid_search(conn, emb, q, limit=15, mode="hybrid", chat_id=filter_chat)
                hyb_filt.append(time.perf_counter() - t)

    print()
    if cold_bin is not None:
        print(f"[cold BINARY KNN k=30] ms  {cold_bin:.0f}  (first query, bit index cold)")
    print(f"[cold fp32 KNN  k=30]  ms  {cold_knn:.0f}  (first query, fp32 vectors cold)")
    print(f"[FTS search    k=30]   ms  {fmt(fts)}")
    print(f"[fp32 KNN      k=30]   ms  {fmt(knn30)}   <- brute-force scan of all vectors")
    if bknn30:
        print(f"[BINARY KNN    k=30]   ms  {fmt(bknn30)}   <- Hamming coarse + fp32 rerank")
    print(f"[HYBRID e2e    lim=15] ms  {fmt(hyb)}   (embed+FTS+KNN+RRF — what the tool runs)")
    if hyb_filt:
        print(f"[HYBRID +chat filter]  ms  {fmt(hyb_filt)}")
    mode = "BINARY (Hamming+rerank)" if has_bin else "fp32 brute-force"
    print(f"\nSemantic path in use: {mode}. Single-user, low QPS.")


if __name__ == "__main__":
    main()
