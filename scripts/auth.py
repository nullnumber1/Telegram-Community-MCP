"""One-time Telegram authorization script.

Default: QR code login (no phone code needed).
Fallback: --phone flag for phone-based auth.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv  # noqa: E402

from src.telegram import create_client  # noqa: E402

load_dotenv(os.path.join(PROJECT_ROOT, "config.env"))


def display_qr(url: str) -> None:
    """Render a QR code as ASCII art in the terminal."""
    import qrcode

    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_L)
    qr.add_data(url)
    qr.make(fit=True)
    qr.print_ascii(invert=True)
    print("\nScan with Telegram: Settings → Devices → Link Desktop Device")


async def qr_auth(client) -> None:
    """Authorize via QR code scan."""
    from telethon.errors import SessionPasswordNeededError

    qr = await client.qr_login()
    display_qr(qr.url)

    while True:
        try:
            await qr.wait(timeout=30)
            break
        except asyncio.TimeoutError:
            print("\nQR expired, generating a new one...\n")
            await qr.recreate()
            display_qr(qr.url)
        except SessionPasswordNeededError:
            pw = os.environ.get("TELEGRAM_2FA_PASSWORD") or input("2FA password: ")
            await client.sign_in(password=pw)
            break


async def phone_auth(client, phone: str) -> None:
    """Authorize via phone number (fallback)."""
    password = os.environ.get("TELEGRAM_2FA_PASSWORD") or (lambda: input("2FA password: "))
    await client.start(phone=phone, password=password)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram authorization")
    parser.add_argument("--phone", help="Use phone-based auth instead of QR code")
    args = parser.parse_args()

    session_path = os.environ.get("SESSION_PATH", "data/session")
    api_id = int(os.environ["TELEGRAM_API_ID"])
    api_hash = os.environ["TELEGRAM_API_HASH"]

    os.makedirs(os.path.dirname(session_path) or ".", exist_ok=True)

    # Delete stale session to avoid conflicts with QR auth
    session_file = f"{session_path}.session"
    if not args.phone and os.path.exists(session_file):
        os.remove(session_file)
        print(f"Removed stale session: {session_file}")

    client = create_client(session_path, api_id, api_hash)
    try:
        await client.connect()
        print("Connected to Telegram.")

        if await client.is_user_authorized():
            print("Already authorized!")
        elif args.phone:
            print(f"Authorizing with phone: {args.phone}")
            await phone_auth(client, args.phone)
        else:
            print("Scan the QR code below to log in:\n")
            await qr_auth(client)

        me = await client.get_me()
        print(f"\nAuthorized as: {me.first_name} {me.last_name or ''} (@{me.username})")
        print(f"Session saved to: {session_file}")
    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
