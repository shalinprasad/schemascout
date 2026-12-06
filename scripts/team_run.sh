#!/usr/bin/env bash
# The course experiments split over four people's Colab machines (see team/README.md).
# Run from the repo root after the setup cells of notebooks/team_colab.ipynb, with
#   JOB  = p1 | p2 | p3 | p4 | merge
#   TEAM = the shared Drive folder's team/ directory (inputs, exchange, results)
#
#   p1 (GPU): tune gamma and k on BIRD train -> publish tuned.yaml -> end-to-end seed 42
#   p2 (GPU): step 3 retrieval on bird + bird_pooled, legacy documents -> end-to-end seed 43
#   p3 (GPU): step 3 retrieval on spider_union, E4, B5 CRUSH4SQL -> end-to-end seed 44
#   p4 (CPU is enough): B6 JAR on bird + spider_union
#   merge: after all four: collect every run, run the checks and the report
#
# Only p1's tuning feeds the others: p2 and p3 start their end-to-end runs once p1 has
# published $TEAM/p1/tuned.yaml (they wait for it). Retrieval runs do not use gamma or
# k (no SQL error yet, and k = 3, 5, 10, 20 is set per evaluation), so they start at once.
# Stops at the first failure; re-running skips finished runs (same config hash, all rows).
set -euo pipefail
PY=".venv/bin/python -W ignore"
JOB="${JOB:?set JOB to p1, p2, p3, p4 or merge}"
TEAM="${TEAM:?set TEAM to the shared team folder}"
step() { echo; echo "===== [$JOB] $* ($(date '+%H:%M:%S'))"; }
M="bm25,dense,b3,concat_evidence,b3_evidence,b4,state_aware"   # step 3 on BIRD
E4="state_aware_fk,state_aware_join,full,full_rerank"

# p2/p3: wait for p1's final tuned.yaml (with gamma and k), then use it.
wait_for_tuned() {
  step "Waiting for person 1's tuned.yaml (gamma, k) in $TEAM/p1/"
  # Drive can show an older copy for a while: wait until the check passes on it.
  until [ -f "$TEAM/p1/tuned.yaml" ] && cp "$TEAM/p1/tuned.yaml" configs/tuned.yaml \
      && $PY scripts/course_checks.py tuned > /dev/null 2>&1; do sleep 60; done
  $PY scripts/course_checks.py tuned
}

case "$JOB" in
p1)
  step "Data: BIRD dev and train, splits"
  if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi
  if [ ! -f data/bird_train/.done ]; then
    rm -rf data/bird_train/* data/bird_train/.[!.]* 2>/dev/null || true  # partial unzip
    make data-train
  fi
  $PY scripts/make_splits.py
  git diff --quiet eval/samples || { echo "dev samples differ from the committed ones"; exit 1; }
  step "Tuning gamma and k on BIRD train (agent runs)"
  [ -f results/tuning/bird_train_tune_e2e.json ] || $PY scripts/tune_e2e.py --config configs/bird_train.yaml
  $PY scripts/course_checks.py tuned
  mkdir -p "$TEAM/p1" && cp configs/tuned.yaml "$TEAM/p1/tuned.yaml"
  echo "published $TEAM/p1/tuned.yaml for persons 2 and 3"
  step "End-to-end, seed 42"
  $PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 42
  ;;
p2)
  step "Data: BIRD dev"
  if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi
  step "Step 3 retrieval on bird and bird_pooled"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$M"
  $PY scripts/run_retrieval.py --config configs/bird_pooled.yaml --methods "$M"
  step "Legacy documents on bird and bird_pooled"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$M" --doc-layout legacy
  $PY scripts/run_retrieval.py --config configs/bird_pooled.yaml --methods "$M" --doc-layout legacy
  wait_for_tuned
  step "End-to-end, seed 43"
  $PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 43
  ;;
p3)
  step "Data: BIRD dev"
  if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi
  step "Step 3 retrieval on spider_union"
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods bm25,dense,b3,b4,state_aware
  step "E4: FK and join-path ablation"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods "$E4"
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods "$E4"
  step "B5 CRUSH4SQL"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods b5_crush
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods b5_crush
  wait_for_tuned
  step "End-to-end, seed 44"
  $PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed 44
  ;;
p4)
  step "Data: BIRD dev"
  if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi
  step "B6 JAR"
  $PY scripts/run_retrieval.py --config configs/bird.yaml --methods b6_jar
  $PY scripts/run_retrieval.py --config configs/spider_union.yaml --methods b6_jar
  ;;
merge)
  step "Collect every person's runs into results/"
  # Each run file comes from exactly one person; the same name twice means a mix-up.
  dup="$(cd "$TEAM" && ls p1/runs p2/runs p3/runs p4/runs 2>/dev/null | grep -E '\.jsonl$' | sort | uniq -d)"
  [ -z "$dup" ] || { echo "run files from two people: $dup"; exit 1; }
  for p in p1 p2 p3 p4; do
    [ -d "$TEAM/$p/runs" ] || { echo "nothing from $p yet ($TEAM/$p/runs)"; exit 1; }
  done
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
  step "One zip of the results to bring back to the laptop"
  zip -qr "$TEAM/../schemascout_results.zip" results/runs/ results/tuning/ \
    results/error_analysis/ results/fk_stats.json results/summary.csv results/figures/ \
    docs/results.md configs/tuned.yaml
  ls -la "$TEAM/../schemascout_results.zip"
  ;;
*) echo "JOB must be p1, p2, p3, p4 or merge"; exit 1 ;;
esac
step "Done"
