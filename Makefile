PYTHON ?= python3.11
VENV   := .venv
BIN    := $(VENV)/bin
PY     := $(BIN)/python -W ignore
CONFIG ?= configs/bird.yaml

.PHONY: setup data data-train data-spider data-baselines erp index splits tune tune-e2e eval e2e report demo test test-slow lint freeze all course bird-pooled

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

## Download BIRD train (69 DBs; used only for tuning) into data/bird_train.
data-train:
	mkdir -p data/bird_train
	cd data/bird_train && curl -L -o train.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip \
		&& unzip -q -o train.zip && rm train.zip \
		&& if [ -d train ]; then mv train/* . && rmdir train; fi \
		&& unzip -q -o train_databases.zip && rm -rf __MACOSX train_databases.zip \
		&& touch .done  # marker: download and unzip finished

## Download Spider 1.0 (166 DBs, for SpiderUnion) into data/spider. Needs `gdown`.
## Google Drive id of the official spider_data.zip (yale-lily.github.io/spider).
data-spider:
	mkdir -p data/spider
	cd data/spider && gdown -O spider_data.zip 1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J \
		&& unzip -q -o spider_data.zip && rm spider_data.zip \
		&& if [ -d spider_data ]; then cp -r spider_data/. . && rm -rf spider_data; fi && rm -rf __MACOSX
	curl -L -o data/spider/spider_UNION.txt https://raw.githubusercontent.com/iMayK/CRUSH4SQL/main/data/spider_UNION.txt

## Published data the baselines need: JAR's query decompositions (B6).
data-baselines:
	mkdir -p data/jar/bird data/jar/spider
	for d in bird spider; do for f in decomp.json dev.json; do \
		curl -L -o data/jar/$$d/$$f https://raw.githubusercontent.com/peterbaile/jar/main/data/$$d/$$f; done; done

## Build the synthetic ERP database and check every gold query.
erp:
	$(PY) scripts/build_erp_db.py --config configs/erp.yaml
	$(PY) scripts/check_erp_questions.py --config configs/erp.yaml

## Build catalog cache + table vectors for CONFIG.
index:
	$(PY) scripts/build_index.py --config $(CONFIG)

## Seeded samples: BIRD train tune / tune_e2e, BIRD dev e2e samples (seeds 42, 43, 44).
splits:
	$(PY) scripts/make_splits.py

## Tune beta, lambda, join depth and the reranker on BIRD train -> configs/tuned.yaml.
tune:
	$(PY) scripts/tune.py --config configs/bird_train.yaml

## Tune gamma and k with agent runs on BIRD train (GPU) -> configs/tuned.yaml.
tune-e2e:
	$(PY) scripts/tune_e2e.py --config configs/bird_train.yaml

## Retrieval evaluation (X1-X3) for CONFIG.
eval:
	$(PY) scripts/run_retrieval.py --config $(CONFIG)

## End-to-end agent evaluation (X4, X5) for CONFIG. Slow on CPU; LLM calls are cached.
e2e:
	$(PY) scripts/run_e2e.py --config $(CONFIG)

## results/summary.csv, figures and docs/results.md from saved runs.
report:
	$(PY) scripts/make_report.py

## The course-proposal experiments, in order (after data, data-train, data-spider,
## data-baselines). GPU steps: tune-e2e, b5_crush, e2e. See notebooks/colab_e2e.ipynb.
course: splits
	$(MAKE) index CONFIG=configs/bird.yaml
	$(MAKE) index CONFIG=configs/bird_train.yaml
	$(MAKE) index CONFIG=configs/spider_union.yaml
	$(MAKE) tune
	$(MAKE) tune-e2e
	$(MAKE) eval CONFIG=configs/bird.yaml
	$(MAKE) eval CONFIG=configs/spider_union.yaml
	$(PY) scripts/run_retrieval.py --config configs/bird.yaml --methods b5_crush,b6_jar
	$(PY) scripts/run_retrieval.py --config configs/spider_union.yaml --methods b5_crush,b6_jar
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

## bird_pooled: BIRD dev questions over all 80 BIRD databases (needs data, data-train
## and configs/tuned.yaml). Step 3 methods; scripts/course_run.sh runs the full order.
bird-pooled:
	$(MAKE) index CONFIG=configs/bird_pooled.yaml
	$(PY) scripts/run_retrieval.py --config configs/bird_pooled.yaml \
		--methods bm25,dense,b3,concat_evidence,b3_evidence,b4,state_aware
