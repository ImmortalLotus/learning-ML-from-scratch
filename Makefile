venv:
	uv venv --python 3.15
	uv sync

run: venv
	uv run refund_lab.py

.PHONY: venv run
