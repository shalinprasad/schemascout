#!/usr/bin/env bash
# Course-proposal experiments in Shalin's order (2026-12-05), for a Colab GPU.
# Run from the repo root after the Colab setup cells (Drive links, venv, Ollama).
# Stops at the first failure (set -e): a failed download, check or tuning step ends
# the run, so nothing later runs on bad inputs. Every finished step is skipped on a
# re-run: indexes with index_meta.json, runs whose output has the same config hash
# and all rows, tuning whose results/tuning file exists.
#
# Two machines can share the work through the same Drive folder (PART=A on one, PART=B
# on the other; default all runs everything here). Each run writes its own file, so the
# parts never write the same output:
#   A: data, indexes, tuning, step 3, step 4, legacy docs, E4, end-to-end seed 42
#   B: waits for A's tuning, then B5 CRUSH4SQL, B6 JAR, end-to-end seeds 43 and 44
#   report: the analysis step, once A and B are both done
set -euo pipefail
PY=".venv/bin/python -W ignore"
PART="${PART:-all}"
case "$PART" in all|A|B|report) ;; *) echo "PART must be all, A, B or report"; exit 1 ;; esac
step() { echo; echo "===== $* ($(date '+%H:%M:%S'))"; }
part() { [ "$PART" = all ] || [[ " $* " == *" $PART "* ]]; }  # does this machine run it?

if part A B; then
step "0. Data and model"
if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi
if [ ! -f data/bird_train/.done ]; then
  rm -rf data/bird_train/* data/bird_train/.[!.]* 2>/dev/null || true  # partial unzip
  make data-train
fi
if [ ! -f data/spider/spider_UNION.txt ]; then make data-spider; fi
if [ ! -f data/jar/spider/decomp.json ]; then make data-baselines; fi
echo "dev DBs $(ls data/bird/dev_databases | wc -l), train DBs $(ls data/bird_train/train_databases | wc -l)"
models="$(ollama list)"  # (not piped into grep -q: pipefail would misfire)
[[ "$models" == *"qwen2.5:7b-instruct"* ]] || { echo "Qwen2.5-7B is not in Ollama"; exit 1; }
$PY scripts/make_splits.py
fi

if part A; then

step "1. Indexes (bird, bird_train, spider_union, bird_pooled; legacy docs for bird + bird_pooled)"
$PY scripts/build_index.py --config configs/bird.yaml
$PY scripts/build_index.py --config configs/bird.yaml --doc-layout legacy
$PY scripts/build_index.py --config configs/bird_train.yaml
$PY scripts/build_index.py --config configs/spider_union.yaml
$PY scripts/build_index.py --config configs/bird_pooled.yaml
$PY scripts/build_index.py --config configs/bird_pooled.yaml --doc-layout legacy
$PY scripts/course_checks.py indexes

step "2. Tuning on BIRD train (beta, lambda, hops, rerank; then gamma, k)"
[ -f results/tuning/bird_train_tune.json ] || $PY scripts/tune.py --config configs/bird_train.yaml
[ -f results/tuning/bird_train_tune_e2e.json ] || $PY scripts/tune_e2e.py --config configs/bird_train.yaml
$PY scripts/course_checks.py tuned
fi

if [ "$PART" = B ]; then
  step "2. Waiting for machine A's tuning (gamma, k)"
  # Drive can show this machine an older tuned.yaml for a while: wait for the check too.
  until [ -f results/tuning/bird_train_tune_e2e.json ] \
    && $PY scripts/course_checks.py tuned > /dev/null 2>&1; do sleep 60; done
  $PY scripts/course_checks.py tuned
fi

if part A; then

step "3. Retrieval with tuned.yaml (bird, bird_pooled, spider_union)"
M="bm25,dense,b3,concat_evidence,b3_evidence,b4,state_aware"
$PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$M"
$PY scripts/run_retrieval.py --config configs/bird_pooled.yaml --methods "$M"
$PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods bm25,dense,b3,b4,state_aware
$PY scripts/course_checks.py breakdown

step "4. 1 - coverage@10"
$PY scripts/course_checks.py miss10

step "Legacy documents on bird and bird_pooled (truncation comparison)"
$PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$M" --doc-layout legacy
$PY scripts/run_retrieval.py --config configs/bird_pooled.yaml --methods "$M" --doc-layout legacy
$PY scripts/course_checks.py legacy-delta

step "5a. E4: FK and join-path ablation"
E4="state_aware_fk,state_aware_join,full,full_rerank"
$PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$E4"
$PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods "$E4"

step "5b. End-to-end, seed 42"
$PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 42

fi

if part B; then
step "5c. B5 CRUSH4SQL and B6 JAR"
$PY scripts/run_retrieval.py --config configs/bird.yaml --methods b5_crush
$PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods b5_crush
$PY scripts/run_retrieval.py --config configs/bird.yaml --methods b6_jar
$PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods b6_jar

step "5d. End-to-end, seeds 43 and 44"
$PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 43
$PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 44

fi

if part report; then
step "Analysis: missing FKs, error analysis, report"
$PY scripts/fk_stats.py
$PY scripts/error_analysis.py
$PY scripts/make_report.py
fi
step "Done ($PART)"
