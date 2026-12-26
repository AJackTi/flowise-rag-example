PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: setup test up down logs demo-offline ping stores upsert chatflows

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

test:
	$(PYTEST) -v

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f flowise

demo-offline:
	$(PYTHON) -m flowise_rag demo-offline

ping:
	$(PYTHON) -m flowise_rag ping

stores:
	$(PYTHON) -m flowise_rag stores

upsert:
	$(PYTHON) -m flowise_rag upsert

chatflows:
	$(PYTHON) -m flowise_rag chatflows
