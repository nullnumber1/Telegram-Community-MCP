"""MCP server for Telegram community search."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from src.db import (
    get_chat_list,
    get_context_messages,
    init_db,
    insert_message,
    insert_vector,
    save_checkpoint,
)
from src.embedder import Embedder
from src.search import format_results, hybrid_search

# Load config
load_dotenv("config.env")

# Logging
os.makedirs("logs", exist_ok=True)
logger = logging.getLogger("tg-community-search")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler("logs/server.log", maxBytes=10 * 1024 * 1024, backupCount=3)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(handler)

# Init DB and Embedder
db_path = os.environ.get("DB_PATH", "data/db.sqlite")
conn = init_db(db_path)
embedder = Embedder()

# Lazy Telegram client (only created for sync tool)
_tg_client = None


def _get_chat_ids() -> list[int]:
    """Parse CHAT_IDS from environment."""
    raw = os.environ.get("CHAT_IDS", "")
    if not raw.strip():
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


async def _get_tg_client():
    global _tg_client
    if _tg_client is None:
        from src.telegram import create_client

        session_path = os.environ.get("SESSION_PATH", "data/session")
        api_id = int(os.environ["TELEGRAM_API_ID"])
        api_hash = os.environ["TELEGRAM_API_HASH"]
        _tg_client = create_client(session_path, api_id, api_hash)
        await _tg_client.start()
    return _tg_client


# MCP Server
mcp = FastMCP("tg-community-search")


@mcp.tool()
def search(
    query: str,
    mode: str = "hybrid",
    limit: int = 15,
    chat_id: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> str:
    """Search Telegram community messages.

    mode=fts — exact word search (fast).
    mode=semantic — meaning-based search (finds similar).
    mode=hybrid — both combined with rank fusion (recommended).
    chat_id — filter by specific chat.
    date_from/date_to — ISO date filter, e.g. "2024-01-01".
    """
    try:
        logger.info(f"Search: query={query!r}, mode={mode}, limit={limit}")
        return hybrid_search(conn, embedder, query, limit, mode, chat_id, date_from, date_to)
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        return f"Search error: {e}"


@mcp.tool()
def get_context(message_id: int, window: int = 10) -> str:
    """Get thread context around a message: window messages before/after,
    plus all replies to the message."""
    try:
        messages = get_context_messages(conn, message_id, window)
        if not messages:
            return f"Message {message_id} not found."
        return format_results(messages)
    except Exception as e:
        logger.error(f"get_context error: {e}", exc_info=True)
        return f"Error: {e}"


@mcp.tool()
def list_chats() -> str:
    """Show indexed chats: name, ID, message count, last sync date."""
    try:
        chats = get_chat_list(conn)
        if not chats:
            return "No indexed chats found."
        lines = []
        for c in chats:
            synced = (
                datetime.fromtimestamp(c["updated_at"]).strftime("%Y-%m-%d %H:%M")
                if c.get("updated_at")
                else "never"
            )
            lines.append(
                f"  {c['chat_name']} | ID: {c['chat_id']} | "
                f"Messages: {c['message_count']} | Last sync: {synced}"
            )
        return "Indexed chats:\n" + "\n".join(lines)
    except Exception as e:
        logger.error(f"list_chats error: {e}", exc_info=True)
        return f"Error: {e}"


@mcp.tool()
async def sync(chat_id: int | None = None) -> str:
    """Sync new messages from Telegram.

    Without arguments — all configured chats.
    With chat_id — only the specified chat.
    Returns the number of added messages.
    """
    try:
        from src.telegram import iter_chat_messages

        client = await _get_tg_client()

        chat_ids = [chat_id] if chat_id else _get_chat_ids()
        if not chat_ids:
            return "No chats configured. Set CHAT_IDS in config.env."

        total_added = 0
        for cid in chat_ids:
            try:
                entity = await client.get_entity(cid)
                chat_name = getattr(entity, "title", str(cid))
                from src.db import get_checkpoint

                min_id = get_checkpoint(conn, cid)
                count = 0
                batch_texts = []
                batch_msgs = []

                async for message in iter_chat_messages(client, entity, min_id=min_id):
                    from src.telegram import _get_sender_name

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
                    batch_msgs.append(rowid)
                    count += 1

                    if len(batch_texts) >= 64:
                        embs = embedder.embed(batch_texts)
                        for mid, emb in zip(batch_msgs, embs):
                            insert_vector(conn, mid, emb)
                        batch_texts.clear()
                        batch_msgs.clear()

                    save_checkpoint(conn, cid, message.id)

                # Process remaining batch
                if batch_texts:
                    embs = embedder.embed(batch_texts)
                    for mid, emb in zip(batch_msgs, embs):
                        insert_vector(conn, mid, emb)

                total_added += count
                logger.info(f"Synced {count} messages from chat {cid}")
            except Exception as e:
                logger.error(f"Sync error for chat {cid}: {e}", exc_info=True)
                return f"Error syncing chat {cid}: {e}"

        return f"Sync complete. Added {total_added} new messages."
    except Exception as e:
        logger.error(f"Sync error: {e}", exc_info=True)
        return f"Sync error: {e}"


@mcp.tool()
def get_stats() -> str:
    """Index statistics: total messages, per-chat breakdown, DB size."""
    try:
        from src.db import get_stats as db_get_stats

        stats = db_get_stats(conn)
        lines = [
            f"Total messages: {stats['total_messages']}",
            f"Total vectors: {stats['total_vectors']}",
            f"DB size: {stats['db_size_mb']} MB",
            "",
            "Per-chat breakdown:",
        ]
        for c in stats["chats"]:
            synced = (
                datetime.fromtimestamp(c["updated_at"]).strftime("%Y-%m-%d %H:%M")
                if c.get("updated_at")
                else "never"
            )
            lines.append(f"  {c['chat_name']}: {c['message_count']} messages | Last sync: {synced}")
        return "\n".join(lines)
    except Exception as e:
        logger.error(f"get_stats error: {e}", exc_info=True)
        return f"Error: {e}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
