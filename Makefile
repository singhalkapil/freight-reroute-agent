.PHONY: demo evals test lint

demo:
	python demo_offline.py

evals:
	python evals/evaluate.py

test:
	pytest -v

lint:
	ruff check src tests evals
