PYTHON ?= python3.11
VENV   := .venv
BIN    := $(VENV)/bin
CONFIG ?= configs/default.yaml

.PHONY: setup index eval demo test test-slow lint freeze

## Create the virtualenv and install the package with dev tools.
setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"

## Build table/rule indexes for CONFIG (script arrives in Phase 1).
index:
	@if [ -f scripts/build_index.py ]; then \
		$(BIN)/python scripts/build_index.py --config $(CONFIG); \
	else echo "scripts/build_index.py not implemented yet (Phase 1)"; fi

## Retrieval evaluation for CONFIG (script arrives in Phase 1).
eval:
	@if [ -f scripts/run_retrieval.py ]; then \
		$(BIN)/python scripts/run_retrieval.py --config $(CONFIG); \
	else echo "scripts/run_retrieval.py not implemented yet (Phase 1)"; fi

## Streamlit demo (arrives in Phase 6).
demo:
	@if [ -f src/schemascout/app/streamlit_app.py ]; then \
		$(BIN)/streamlit run src/schemascout/app/streamlit_app.py; \
	else echo "Streamlit app not implemented yet (Phase 6)"; fi

test:
	$(BIN)/pytest -q

## Heavy smoke tests: embedding model + Ollama.
test-slow:
	$(BIN)/pytest -q -m slow

lint:
	$(BIN)/ruff check .

## Pin exact versions (spec 5.2 step 7).
freeze:
	$(BIN)/pip freeze --exclude-editable > requirements.txt
