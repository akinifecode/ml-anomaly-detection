.PHONY: install test run train evaluate demo lint docker-build docker-run clean

install:
	python -m pip install -r requirements.txt

test:
	pytest

run:
	uvicorn app.main:app --reload --port 8000

train:
	python -m app.cli train

evaluate:
	python -m app.cli evaluate

demo:
	python -m app.cli demo

lint:
	ruff check app tests

docker-build:
	docker build -t ml-anomaly-detection .

docker-run:
	docker run --rm -p 8000:8000 ml-anomaly-detection

clean:
	rm -rf .data .pytest_cache .ruff_cache **/__pycache__
