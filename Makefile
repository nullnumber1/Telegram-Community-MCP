.PHONY: all install auth ingest chats dev test lint clean deploy restart status logs remote-auth remote-sync

APP_NAME    := tg-community-search
VERSION     := 1.0.0
SERVICE     := tg-search

# Remote deployment — set these env vars or override on command line:
#   make deploy REMOTE_HOST=192.168.1.42 REMOTE_USER=myuser REMOTE_PASS=mypass
REMOTE_HOST ?=
REMOTE_USER ?=
REMOTE_PASS ?=
REMOTE_DIR  := /home/$(REMOTE_USER)/$(APP_NAME)

SSH_CMD := sshpass -p '$(REMOTE_PASS)' ssh -o StrictHostKeyChecking=no $(REMOTE_USER)@$(REMOTE_HOST)
SCP_CMD := sshpass -p '$(REMOTE_PASS)' scp -o StrictHostKeyChecking=no -r

_check_remote:
	@[ -n "$(REMOTE_HOST)" ] || (echo "Error: set REMOTE_HOST, REMOTE_USER, REMOTE_PASS" && exit 1)
	@[ -n "$(REMOTE_USER)" ] || (echo "Error: set REMOTE_HOST, REMOTE_USER, REMOTE_PASS" && exit 1)
	@[ -n "$(REMOTE_PASS)" ] || (echo "Error: set REMOTE_HOST, REMOTE_USER, REMOTE_PASS" && exit 1)

all: install

install:
	@echo "Installing dependencies..."
	uv sync

auth:
	@echo "Running Telegram auth (one-time setup)..."
	uv run python scripts/auth.py

ingest:
	@echo "Starting full ingestion..."
	uv run python scripts/ingest.py

chats:
	uv run python scripts/list_chats.py

dev:
	uv run mcp dev server.py

test:
	uv run pytest -x -v

lint:
	uv run ruff check . --fix
	uv run ruff format .

clean:
	@rm -rf logs/*.log
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -name "*.pyc" -delete

# ── DEPLOY TO REMOTE SERVER ──────────────────────────────────────────────

deploy: _check_remote
	@echo "Deploying $(APP_NAME) to $(REMOTE_HOST)..."
	@which sshpass > /dev/null || (echo "Install: brew install sshpass (mac) or apt install sshpass (linux)" && exit 1)
	$(SSH_CMD) "mkdir -p $(REMOTE_DIR)"
	$(SCP_CMD) \
		server.py src/ scripts/ pyproject.toml uv.lock config.env \
		$(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/
	$(SCP_CMD) $(APP_NAME).service \
		$(REMOTE_USER)@$(REMOTE_HOST):/tmp/$(APP_NAME).service
	$(SSH_CMD) "cd $(REMOTE_DIR) && curl -LsSf https://astral.sh/uv/install.sh | sh 2>/dev/null || true && ~/.local/bin/uv sync --no-dev"
	$(SSH_CMD) "\
		echo '$(REMOTE_PASS)' | sudo -S bash -c '\
		mv /tmp/$(APP_NAME).service /etc/systemd/system/$(SERVICE).service && \
		systemctl daemon-reload && \
		systemctl enable $(SERVICE) && \
		systemctl restart $(SERVICE)' && \
		echo 'Service $(SERVICE) started'"
	@echo "Deploy complete! Run: make logs"

restart: _check_remote
	$(SSH_CMD) "echo '$(REMOTE_PASS)' | sudo -S systemctl restart $(SERVICE)"
	@echo "Service restarted"

status: _check_remote
	$(SSH_CMD) "echo '$(REMOTE_PASS)' | sudo -S systemctl status $(SERVICE)" || true

logs: _check_remote
	$(SSH_CMD) "echo '$(REMOTE_PASS)' | sudo -S journalctl -u $(SERVICE) --no-pager -n 50"

remote-auth: _check_remote
	$(SSH_CMD) -t "cd $(REMOTE_DIR) && ~/.local/bin/uv run python scripts/auth.py"

remote-sync: _check_remote
	$(SSH_CMD) "cd $(REMOTE_DIR) && ~/.local/bin/uv run python scripts/ingest.py"
