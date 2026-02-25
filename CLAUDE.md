# CLAUDE.md — agent instructions

## Development commands

### Run tests
uv run pytest -x -v

### Linting and formatting
uv run ruff check . --fix
uv run ruff format .

### Test MCP server locally
uv run mcp dev server.py

## Architectural decisions

- Telethon: strictly v1.42.x. DO NOT use v2 alpha. Parameter is `api_hash`, NOT `api_secret`.
- MCP FastMCP: import ONLY from `mcp.server.fastmcp`. NOT from standalone `fastmcp` package.
- sqlite-vec: KNN query MUST contain `k = N`. Without it — OperationalError.
- SentenceTransformer.encode(): parameter `normalize_embeddings=True`, NOT `return_tensors`.
- All paths in claude_desktop_config.json must be absolute.
- DB always in WAL mode: `PRAGMA journal_mode=WAL`.
- Message ID: composite `chat_id * 10_000_000_000 + message_id` to avoid cross-chat collisions.

## Project structure

src/db.py          — DB initialization, CRUD, FTS queries, sqlite-vec queries
src/embedder.py    — model loading, embed(texts) -> np.ndarray
src/telegram.py    — TelegramClient wrapper, iter_messages with checkpoint
src/search.py      — hybrid search: FTS + KNN + RRF fusion
server.py          — FastMCP entry point, tool definitions
scripts/auth.py    — first-time Telegram authorization
scripts/ingest.py  — full import / incremental import via --chat-id
scripts/list_chats.py — list all account dialogs

## What NOT to do

- Do NOT index media files, stickers, polls — only message.text
- Do NOT use transport="sse" — only transport="stdio"
- Do NOT store api_hash or session in git
- Do NOT make sync synchronous — it must be async
