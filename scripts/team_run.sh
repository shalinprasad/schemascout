#!/usr/bin/env bash
# The course experiments split over four people's Colab machines (see team/README.md).
# Run from the repo root after the setup cells of the team notebook, with
#   JOB = p1 | p2 | p3 | p4 | merge
#
#   p1 (GPU): tune gamma and k on BIRD train, then end-to-end seed 42
#   p2 (GPU): step 3 retrieval on bird + bird_pooled, legacy documents;
#             round 2 (once Shalin has put p1's gamma and k in the notebook): end-to-end seed 43
#   p3 (GPU): step 3 retrieval on spider_union, E4, B5 CRUSH4SQL; round 2: end-to-end seed 44
#   p4 (CPU is enough): B6 JAR on bird + spider_union
#   merge: every person's results unzipped under $TEAM/<job>/: checks and the report
#
# Two tuned files:
#   configs/tuned_base.yaml  beta, lambda, hops, reranker (BIRD train, scripts/tune.py);
#                            every retrieval run uses it, so a run is the same run in
#                            round 1 and round 2 (same config hash: skipped, not redone).
#                            Retrieval never uses gamma or k: there is no SQL error yet
#                            (the error term is zero) and k = 3, 5, 10, 20 is set per run.
#   configs/tuned.yaml       the same plus gamma and k (p1 writes them); end-to-end only.
# Stops at the first failure; re-running skips finished runs and finished indexes.
set -euo pipefail
PY=".venv/bin/python -W ignore"
JOB="${JOB:?set JOB to p1, p2, p3, p4 or merge}"
step() { echo; echo "===== [$JOB] $* ($(date '+%H:%M:%S'))"; }
M="bm25,dense,b3,concat_evidence,b3_evidence,b4,state_aware"   # step 3 on BIRD
E4="state_aware_fk,state_aware_join,full,full_rerank"
BASE="--tuned configs/tuned_base.yaml"

bird_dev() { if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi; }
bird_train() {
  if [ ! -f data/bird_train/.done ]; then
    rm -rf data/bird_train/* data/bird_train/.[!.]* 2>/dev/null || true  # partial unzip
    make data-train
  fi
}
spider() { if [ ! -f data/spider/spider_UNION.txt ]; then make data-spider; fi; }
index() { $PY scripts/build_index.py --config "configs/$1.yaml" "${@:2}"; }  # skips if built
round2() {  # p2/p3: the end-to-end run needs gamma and k from p1
  if $PY scripts/course_checks.py tuned > /dev/null 2>&1; then
    $PY scripts/course_checks.py tuned
    step "End-to-end, seed $1"
    $PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed "$1"
  else
    step "Round 1 finished. The end-to-end run (seed $1) waits for person 1's gamma and k:"
    echo "when Shalin has put them in the notebook, press Run all again (finished runs are skipped)."
  fi
}

case "$JOB" in
p1)
  step "Data: BIRD dev and train, splits, indexes"
  bird_dev; bird_train
  $PY scripts/make_splits.py
  git diff --quiet eval/samples || { echo "dev samples differ from the committed ones"; exit 1; }
  index bird; index bird_train
  step "Tuning gamma and k on BIRD train (agent runs)"
  [ -f results/tuning/bird_train_tune_e2e.json ] || $PY scripts/tune_e2e.py --config configs/bird_train.yaml
  $PY scripts/course_checks.py tuned
  echo ">>> Send Shalin these two values (also in configs/tuned.yaml in your results zip):"
  grep -E "gamma|^k:" configs/tuned.yaml
  step "End-to-end, seed 42"
  $PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 42
  ;;
p2)
  step "Data: BIRD dev and train (train only for the bird_pooled index), indexes"
  bird_dev; bird_train
  index bird; index bird --doc-layout legacy
  index bird_pooled; index bird_pooled --doc-layout legacy
  step "Step 3 retrieval on bird and bird_pooled"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$M" $BASE
  $PY scripts/run_retrieval.py --config configs/bird_pooled.yaml --methods "$M" $BASE
  step "Legacy documents on bird and bird_pooled"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$M" --doc-layout legacy $BASE
  $PY scripts/run_retrieval.py --config configs/bird_pooled.yaml --methods "$M" --doc-layout legacy $BASE
  round2 43
  ;;
p3)
  step "Data: BIRD dev, Spider, indexes"
  bird_dev; spider
  index bird; index spider_union
  step "Step 3 retrieval on spider_union"
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods bm25,dense,b3,b4,state_aware $BASE
  step "E4: FK and join-path ablation"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$E4" $BASE
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods "$E4" $BASE
  step "B5 CRUSH4SQL"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods b5_crush $BASE
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods b5_crush $BASE
  round2 44
  ;;
p4)
  step "Data: BIRD dev, Spider, JAR decompositions, indexes"
  bird_dev; spider
  if [ ! -f data/jar/spider/decomp.json ]; then make data-baselines; fi
  index bird; index spider_union
  step "B6 JAR"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods b6_jar $BASE
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods b6_jar $BASE
  ;;
merge)
  TEAM="${TEAM:?set TEAM to the folder with p1 p2 p3 p4 unzipped}"
  bird_dev; spider   # fk_stats and the error analysis read the databases
  step "Collect every person's runs into results/"
  for p in p1 p2 p3 p4; do
    [ -d "$TEAM/$p/runs" ] || { echo "nothing from $p ($TEAM/$p/runs)"; exit 1; }
  done
  # Each run file comes from exactly one person; the same name twice means a mix-up.
  dup="$(cd "$TEAM" && ls p1/runs p2/runs p3/runs p4/runs | grep -E '\.jsonl$' | sort | uniq -d)"
  [ -z "$dup" ] || { echo "run files from two people: $dup"; exit 1; }
  # Older runs with the same names (earlier sessions) are moved aside, never overwritten.
  mkdir -p results/runs_superseded
  for p in p1 p2 p3 p4; do
    for f in "$TEAM/$p/runs/"*; do
      name="$(basename "$f")"
      if [ -e "results/runs/$name" ] && ! cmp -s "$f" "results/runs/$name"; then
        mv "results/runs/$name" "results/runs_superseded/$name"
      fi
    done
    cp "$TEAM/$p/runs/"* results/runs/
    echo "$p: $(ls "$TEAM/$p/runs" | grep -c '\.jsonl$') run files"
  done
  cp "$TEAM/p1/tuned.yaml" configs/tuned.yaml
  cp "$TEAM/p1/tuning/"*.json results/tuning/
  $PY scripts/course_checks.py tuned
  step "Checks: breakdown, 1 - C@10, legacy vs budget"
  $PY scripts/course_checks.py breakdown
  $PY scripts/course_checks.py miss10
  $PY scripts/course_checks.py legacy-delta
  step "Analysis: missing FKs, error analysis, report"
  $PY scripts/fk_stats.py
  $PY scripts/error_analysis.py
  $PY scripts/make_report.py
  ;;
*) echo "JOB must be p1, p2, p3, p4 or merge"; exit 1 ;;
esac
step "Done"
