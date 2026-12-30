.PHONY: install sync run run-mcp-bank dataset dataset-upload docker-build docker-run

install sync:
	uv sync

run:
	uv run python -m assistant.main

run-mcp-bank:
	uv run --directory mcp/mcp-bank-agent python server.py

dataset:
	uv run python -m assistant.dataset_synthesizer

dataset-upload:
	uv run python -m assistant.dataset_synthesizer upload

docker-build:
	docker build -t assistant .

docker-run:
	docker run --rm --env-file .env assistant
