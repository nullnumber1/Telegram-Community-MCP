"""Monitor ingestion progress: messages, vectors, DB size. Updates every 60s."""

from __future__ import annotations

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(PROJECT_ROOT, "config.env"))


def main():
    import sqlite3

    import sqlite_vec

    db_path = os.environ.get("DB_PATH", "data/db.sqlite")
    if not os.path.exists(db_path):
        print(f"DB not found at {db_path}")
        sys.exit(1)

    prev_count = 0
    prev_time = time.time()

    while True:
        try:
            conn = sqlite3.connect(db_path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)

            count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            vec = conn.execute("SELECT COUNT(*) FROM vec_messages").fetchone()[0]
            cp = conn.execute("SELECT last_msg_id FROM sync_state").fetchone()
            last_id = cp[0] if cp else 0
            conn.close()

            db_size = os.path.getsize(db_path) / (1024 * 1024)
            wal_path = db_path + "-wal"
            wal_size = os.path.getsize(wal_path) / (1024 * 1024) if os.path.exists(wal_path) else 0

            now = time.time()
            elapsed = now - prev_time
            rate = (count - prev_count) / (elapsed / 60) if elapsed > 0 and prev_count > 0 else 0
            prev_count = count
            prev_time = now

            ts = time.strftime("%H:%M:%S")
            print(
                f"[{ts}] "
                f"msgs: {count:,} | "
                f"vecs: {vec:,} | "
                f"last_msg_id: {last_id:,} | "
                f"db: {db_size:.1f} MB (+{wal_size:.1f} MB WAL) | "
                f"rate: {rate:,.0f} msg/min",
                flush=True,
            )
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Error: {e}", flush=True)

        time.sleep(60)


if __name__ == "__main__":
    main()
