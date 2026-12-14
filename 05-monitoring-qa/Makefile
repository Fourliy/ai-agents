.PHONY: install sync run dataset dataset-upload docker-build docker-run

install sync:
	uv sync

run:
	uv run python -m assistant.main

dataset:
	uv run python -m assistant.dataset_synthesizer

dataset-upload:
	uv run python -m assistant.dataset_synthesizer upload

docker-build:
	docker build -t assistant .

docker-run:
	docker run --rm --env-file .env assistant
