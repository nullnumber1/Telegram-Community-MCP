"""List all Telegram dialogs for the authenticated account."""

from __future__ import annotations

import asyncio
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

from src.telegram import create_client, get_dialogs

load_dotenv(os.path.join(PROJECT_ROOT, "config.env"))


async def main():
    session_path = os.environ.get("SESSION_PATH", "data/session")
    api_id = int(os.environ["TELEGRAM_API_ID"])
    api_hash = os.environ["TELEGRAM_API_HASH"]

    client = create_client(session_path, api_id, api_hash)
    await client.start()

    try:
        dialogs = await get_dialogs(client)

        print(f"\n{'ID':>15} | {'Name':<40} | {'Type':<12} | {'Members':>7}")
        print("-" * 82)
        for d in dialogs:
            members = str(d["members"]) if d["members"] is not None else "-"
            print(f"{d['id']:>15} | {d['name']:<40} | {d['type']:<12} | {members:>7}")

        print(f"\nTotal: {len(dialogs)} dialogs")
    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
