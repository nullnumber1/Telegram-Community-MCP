"""Telegram module: Telethon v1 wrapper for message iteration and dialog listing."""

from __future__ import annotations

from telethon import TelegramClient
from telethon.tl.types import Channel, User


def create_client(session_path: str, api_id: int, api_hash: str) -> TelegramClient:
    """Create a TelegramClient (does NOT start it — caller must use async with or .start())."""
    return TelegramClient(
        session=session_path,
        api_id=api_id,
        api_hash=api_hash,
    )


def _get_sender_name(message) -> str | None:
    """Extract sender name from a Telethon message."""
    sender = message.sender
    if sender is None:
        return None
    if isinstance(sender, User):
        parts = [sender.first_name or "", sender.last_name or ""]
        return " ".join(p for p in parts if p) or None
    if isinstance(sender, Channel):
        return sender.title
    return None


async def iter_chat_messages(client: TelegramClient, entity, min_id: int = 0):
    """Async generator yielding text messages from oldest to newest.

    Args:
        client: Started TelegramClient.
        entity: Chat ID or entity to iterate.
        min_id: Only fetch messages after this ID (for incremental sync).

    Yields:
        Telethon Message objects with non-empty .text
    """
    async for message in client.iter_messages(
        entity=entity,
        reverse=True,
        min_id=min_id,
        limit=None,
        wait_time=1,
    ):
        if message.text:
            yield message


async def get_dialogs(client: TelegramClient) -> list[dict]:
    """Get list of all dialogs with type detection."""
    dialogs = []
    async for dialog in client.iter_dialogs():
        if dialog.is_channel and dialog.is_group:
            dtype = "supergroup"
        elif dialog.is_group and not dialog.is_channel:
            dtype = "group"
        elif dialog.is_channel and not dialog.is_group:
            dtype = "channel"
        else:
            dtype = "private"

        entity = dialog.entity
        members = getattr(entity, "participants_count", None)

        dialogs.append(
            {
                "id": dialog.id,
                "name": dialog.name or "(unnamed)",
                "type": dtype,
                "members": members,
            }
        )
    return dialogs
