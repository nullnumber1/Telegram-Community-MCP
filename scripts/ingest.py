"""Ingest script: full import or reindex of Telegram message history."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

from src.db import (
    build_binary_index,
    get_checkpoint,
    init_db,
    insert_message,
    insert_vectors_batch,
    save_checkpoint,
)
from src.embedder import Embedder

load_dotenv(os.path.join(PROJECT_ROOT, "config.env"))


def get_chat_ids(override: int | None = None) -> list[int]:
    if override:
        return [override]
    raw = os.environ.get("CHAT_IDS", "")
    if not raw.strip():
        print("Error: CHAT_IDS not set in config.env")
        sys.exit(1)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def reindex(conn, embedder: Embedder):
    """Reindex: regenerate embeddings from existing DB messages without re-fetching."""
    print("Reindexing: regenerating embeddings from existing messages...")

    # Clear vectors (both fp32 and binary mirror)
    conn.execute("DELETE FROM vec_messages")
    conn.execute("DELETE FROM vec_messages_bin")
    conn.commit()

    # Rebuild FTS
    conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    conn.commit()

    # Process all messages in batches
    cursor = conn.execute("SELECT id, text FROM messages ORDER BY id")
    batch_ids = []
    batch_texts = []
    total = 0

    while True:
        rows = cursor.fetchmany(64)
        if not rows:
            break
        for row in rows:
            batch_ids.append(row[0])
            batch_texts.append(row[1])

        embeddings = embedder.embed(batch_texts)
        insert_vectors_batch(conn, batch_ids, embeddings)
        total += len(batch_ids)
        print(f"  Reindexed: {total} messages", end="\r")

        batch_ids.clear()
        batch_texts.clear()

    print(f"\nReindex complete: {total} messages processed.")


async def ingest(conn, embedder: Embedder, chat_ids: list[int]):
    """Fetch messages from Telegram and insert with embeddings."""
    from src.telegram import _get_sender_name, create_client, iter_chat_messages

    session_path = os.environ.get("SESSION_PATH", "data/session")
    api_id = int(os.environ["TELEGRAM_API_ID"])
    api_hash = os.environ["TELEGRAM_API_HASH"]

    client = create_client(session_path, api_id, api_hash)
    await client.start()

    try:
        for cid in chat_ids:
            entity = await client.get_entity(cid)
            chat_name = getattr(entity, "title", str(cid))
            min_id = get_checkpoint(conn, cid)

            print(f"\nChat: {chat_name} (ID: {cid}), resuming from msg_id={min_id}")

            count = 0
            batch_texts = []
            batch_ids = []
            last_msg_id = min_id

            async for message in iter_chat_messages(client, entity, min_id=min_id):
                msg_dict = {
                    "chat_id": cid,
                    "msg_id": message.id,
                    "chat_name": chat_name,
                    "sender_id": message.sender_id,
                    "sender_name": _get_sender_name(message),
                    "text": message.text,
                    "date": int(message.date.timestamp()),
                    "reply_to_msg_id": message.reply_to_msg_id,
                    "thread_id": None,
                }

                rowid = insert_message(conn, msg_dict)
                batch_texts.append(message.text)
                batch_ids.append(rowid)
                count += 1
                last_msg_id = message.id

                if len(batch_texts) >= 64:
                    embeddings = embedder.embed(batch_texts)
                    insert_vectors_batch(conn, batch_ids, embeddings)
                    save_checkpoint(conn, cid, last_msg_id)
                    print(f"  Imported: {count} messages", end="\r")
                    batch_texts.clear()
                    batch_ids.clear()

            # Process remaining batch
            if batch_texts:
                embeddings = embedder.embed(batch_texts)
                insert_vectors_batch(conn, batch_ids, embeddings)
                save_checkpoint(conn, cid, last_msg_id)

            print(f"\n  Chat {chat_name}: {count} new messages imported.")
    finally:
        await client.disconnect()


def main():
    parser = argparse.ArgumentParser(description="Ingest Telegram messages")
    parser.add_argument("--chat-id", type=int, help="Specific chat ID to ingest")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Rebuild vectors and FTS from existing DB (no Telegram re-fetch)",
    )
    parser.add_argument(
        "--build-binary",
        action="store_true",
        help="Build the binary (bit) index from existing fp32 vectors "
        "— no re-embedding, no Telegram fetch",
    )
    args = parser.parse_args()

    db_path = os.environ.get("DB_PATH", "data/db.sqlite")
    conn = init_db(db_path)

    if args.build_binary:
        import time

        print("Building binary index from existing fp32 vectors (no re-embedding)...")
        t0 = time.time()
        n = build_binary_index(conn)
        print(f"Done: {n:,} binary vectors built in {time.time() - t0:.1f}s")
        return

    embedder = Embedder()
    if args.reindex:
        reindex(conn, embedder)
    else:
        chat_ids = get_chat_ids(args.chat_id)
        asyncio.run(ingest(conn, embedder, chat_ids))


if __name__ == "__main__":
    main()
