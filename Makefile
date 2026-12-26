PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: setup lock test up down logs demo-offline ping stores upsert chatflows

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --require-hashes -r requirements.lock
	.venv/bin/pip install --no-deps -e .

# Refresh requirements.lock after changing dependencies in pyproject.toml (needs uv)
lock:
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 --generate-hashes --upgrade -o requirements.lock

test:
	$(PYTEST) -v

up:
	mkdir -p flowise-data
	@# The container runs as UID 1000. On Linux, bind mounts keep host ownership, so hand the data folder to it.
	@if [ "$$(uname -s)" = "Linux" ]; then \
		docker compose run --rm --no-deps --user 0:0 --entrypoint sh flowise -c \
			"chown -R 1000:1000 /home/node/.flowise"; \
	fi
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
