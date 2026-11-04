PYTHON ?= python3.11
VENV   := .venv
BIN    := $(VENV)/bin
PY     := $(BIN)/python -W ignore
CONFIG ?= configs/bird.yaml

.PHONY: setup data erp index splits tune eval e2e report demo test test-slow lint freeze all

## Create the virtualenv and install the package with dev tools.
setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"

## Download BIRD dev (about 350 MB zipped, 1.4 GB unzipped) into data/bird.
data:
	mkdir -p data/bird
	cd data/bird && curl -L -o dev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip \
		&& unzip -q -o dev.zip && mv dev_20240627/* . && rmdir dev_20240627 \
		&& unzip -q -o dev_databases.zip && rm -rf __MACOSX dev.zip dev_databases.zip

## Build the synthetic ERP database and check every gold query.
erp:
	$(PY) scripts/build_erp_db.py --config configs/erp.yaml
	$(PY) scripts/check_erp_questions.py --config configs/erp.yaml

## Build catalog cache + table vectors for CONFIG.
index:
	$(PY) scripts/build_index.py --config $(CONFIG)

## Seeded BIRD splits (e2e sample, tune, test).
splits:
	$(PY) scripts/make_splits.py --config configs/bird.yaml

## Tune beta and lambda on the BIRD tune split -> configs/tuned.yaml.
tune:
	$(PY) scripts/tune.py --config configs/bird.yaml

## Retrieval evaluation (X1-X3) for CONFIG.
eval:
	$(PY) scripts/run_retrieval.py --config $(CONFIG)

## End-to-end agent evaluation (X4, X5) for CONFIG. Slow on CPU; LLM calls are cached.
e2e:
	$(PY) scripts/run_e2e.py --config $(CONFIG)

## results/summary.csv, figures and docs/results.md from saved runs.
report:
	$(PY) scripts/make_report.py

## Everything after setup + data, in order.
all: erp splits
	$(MAKE) index CONFIG=configs/bird.yaml
	$(MAKE) index CONFIG=configs/erp.yaml
	$(MAKE) tune
	$(MAKE) eval CONFIG=configs/bird.yaml
	$(MAKE) eval CONFIG=configs/erp.yaml
	$(MAKE) e2e CONFIG=configs/erp.yaml
	$(MAKE) e2e CONFIG=configs/bird.yaml
	$(MAKE) report

## Streamlit demo.
demo:
	$(BIN)/streamlit run src/schemascout/app/streamlit_app.py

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
