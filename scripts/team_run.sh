#!/usr/bin/env bash
# The course experiments split over four people's Colab machines, passing the baton
# through the shared drive $TEAM (see team/README.md). Run from the repo root after the
# setup cells of the team notebook, with JOB = p1 | p2 | p3 | p4 | merge.
#
#   p1 (GPU): tune gamma and k on BIRD train -> publish $TEAM/p1/tuned.yaml -> e2e seed 42
#   p2 (GPU): step 3 retrieval on bird + bird_pooled, legacy documents
#             -> waits for $TEAM/p1/tuned.yaml -> end-to-end seed 43
#   p3 (GPU): step 3 retrieval on spider_union, E4, B5 CRUSH4SQL -> waits -> e2e seed 44
#   p4 (CPU is enough): B6 JAR
#   Each job writes $TEAM/<job>/DONE at the end; whichever job finishes last sees all
#   four and runs the merge (checks, missing FKs, error analysis, report) into
#   $TEAM/schemascout_results.zip. JOB=merge runs only the merge (to repeat it by hand).
#
# Two tuned files:
#   configs/tuned_base.yaml  beta, lambda, hops, reranker (BIRD train, scripts/tune.py);
#                            every retrieval run uses it. Retrieval never uses gamma or
#                            k: there is no SQL error yet (the error term is zero) and
#                            k = 3, 5, 10, 20 is set per evaluation.
#   configs/tuned.yaml       the same plus gamma and k (from p1); end-to-end runs only.
# Stops at the first failure; re-running skips finished runs and finished indexes.
set -euo pipefail
PY=".venv/bin/python -W ignore"
JOB="${JOB:?set JOB to p1, p2, p3, p4 or merge}"
TEAM="${TEAM:?set TEAM to the shared drive folder}"
step() { echo; echo "===== [$JOB] $* ($(date '+%H:%M:%S'))"; }
# A message for the person at this machine: what to tell whom (easy to spot in the log).
say() {
  echo; echo "################################################################################"
  for line in "$@"; do echo "##  $line"; done
  echo "################################################################################"; echo
}
M="bm25,dense,b3,concat_evidence,b3_evidence,b4,state_aware"   # step 3 on BIRD
E4="state_aware_fk,state_aware_join,full,full_rerank"
BASE="--tuned configs/tuned_base.yaml"
# Folders this job writes to (the notebook links most of them; create any missing one).
mkdir -p "$TEAM/$JOB" results/runs results/tuning results/error_analysis docs data
# p1-p4 must save into the shared drive (the notebook links results/ there): stop at once
# rather than run for hours and leave the results on a Colab disk that gets erased.
if [ "$JOB" != merge ]; then
  for rel in runs tuning; do
    [ "$(cd "results/$rel" && pwd -P)" = "$(cd "$TEAM/$JOB/$rel" 2>/dev/null && pwd -P)" ] \
      || { echo "STOPPED: results/$rel is not linked to $TEAM/$JOB/$rel (run the notebook cells in order)"; exit 1; }
  done
fi

bird_dev() { if [ "$(ls data/bird/dev_databases 2>/dev/null | wc -l)" -ne 11 ]; then make data; fi; }
bird_train() {
  if [ ! -f data/bird_train/.done ]; then
    rm -rf data/bird_train/* data/bird_train/.[!.]* 2>/dev/null || true  # partial unzip
    make data-train
  fi
}
spider() { if [ ! -f data/spider/spider_UNION.txt ]; then make data-spider; fi; }
index() { $PY scripts/build_index.py --config "configs/$1.yaml" "${@:2}"; }  # skips if built

# p2/p3: wait for p1's tuned.yaml (gamma, k), then run the end-to-end seed.
e2e_after_p1() {
  step "Waiting for person 1's gamma and k ($TEAM/p1/tuned.yaml); checks every minute"
  # Drive can show an older copy for a while: wait until the check passes on it.
  until [ -f "$TEAM/p1/tuned.yaml" ] && cp "$TEAM/p1/tuned.yaml" configs/tuned.yaml \
      && $PY scripts/course_checks.py tuned > /dev/null 2>&1; do sleep 60; done
  $PY scripts/course_checks.py tuned
  step "End-to-end, seed $1"
  $PY scripts/run_e2e.py --config configs/bird.yaml --sample-seed "$1"
}

merge() {
  step "Merge: every person's runs (works on this machine's disk, results go to $TEAM)"
  # Everything the merge reads must be there; say exactly what is missing.
  need=("$TEAM/p1/tuned.yaml" "$TEAM/base/bird_train_tune.json")
  for p in p1 p2 p3 p4; do need+=("$TEAM/$p/DONE" "$TEAM/$p/runs"); done
  for f in "${need[@]}"; do [ -e "$f" ] || { echo "MERGE STOPPED: missing $f"; exit 1; }; done
  ls "$TEAM/p1/tuning/"*.json > /dev/null 2>&1 || { echo "MERGE STOPPED: no files in $TEAM/p1/tuning"; exit 1; }
  # Each run file comes from exactly one person; the same name twice means a mix-up.
  dup="$(cd "$TEAM" && ls p1/runs p2/runs p3/runs p4/runs | grep -E '\.jsonl$' | sort | uniq -d)"
  [ -z "$dup" ] || { echo "run files from two people: $dup"; exit 1; }
  for rel in runs tuning error_analysis; do rm -rf "results/$rel"; mkdir -p "results/$rel"; done
  for p in p1 p2 p3 p4; do
    cp "$TEAM/$p/runs/"* results/runs/ 2>/dev/null || true   # a job may have none
    echo "$p: $(ls "$TEAM/$p/runs" | grep -c '\.jsonl$') run files"
  done
  rm -f configs/tuned.yaml && cp "$TEAM/p1/tuned.yaml" configs/tuned.yaml
  cp "$TEAM/p1/tuning/"*.json results/tuning/
  cp "$TEAM/base/"*.json results/tuning/   # scripts/tune.py trials (beta, lambda, hops)
  $PY scripts/course_checks.py tuned
  bird_dev; spider   # fk_stats and the error analysis read the databases
  index bird; index spider_union
  step "Checks: breakdown, 1 - C@10, legacy vs budget"
  $PY scripts/course_checks.py breakdown
  $PY scripts/course_checks.py miss10
  $PY scripts/course_checks.py legacy-delta
  step "Analysis: missing FKs, error analysis, report"
  $PY scripts/fk_stats.py
  $PY scripts/error_analysis.py
  $PY scripts/make_report.py
  z="$(mktemp -d)/schemascout_results.zip"
  zip -qr "$z" results/runs results/tuning results/error_analysis \
    results/fk_stats.json results/summary.csv results/figures docs/results.md configs/tuned.yaml
  cp "$z" "$TEAM/schemascout_results.zip"
  echo "merged by $JOB at $(date)" > "$TEAM/MERGED"
  echo "ALL RESULTS: $TEAM/schemascout_results.zip"
  say "ALL FOUR JOBS ARE MERGED. Please message Shalin:" \
      "  'Everything is done: schemascout_results.zip is in the shared drive.'"
}

# After a job: if all four are done, the job that finished last merges. Two jobs ending
# within a minute could both get here: each writes its name to MERGE_CLAIM, waits two
# minutes for Drive to sync, and only the name still in the file merges.
merge_if_last() {
  for p in p1 p2 p3 p4; do
    [ -f "$TEAM/$p/DONE" ] || { echo "$p is not finished yet: the last job to finish merges"; return 0; }
  done
  [ -f "$TEAM/MERGED" ] && { echo "already merged: $(cat "$TEAM/MERGED")"; return 0; }
  echo "$JOB" > "$TEAM/MERGE_CLAIM"; sleep 120
  [ "$(cat "$TEAM/MERGE_CLAIM")" = "$JOB" ] || { echo "$(cat "$TEAM/MERGE_CLAIM") merges"; return 0; }
  merge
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
  # configs/tuned.yaml is $TEAM/p1/tuned.yaml (linked by the notebook): persons 2 and 3
  # are waiting for it and start their end-to-end runs as soon as it is complete.
  echo "gamma and k are in $TEAM/p1/tuned.yaml for persons 2 and 3"
  say "TUNING SUCCESSFUL: gamma and k are saved in the shared drive." \
      "Manuj, please message Sachin and Mauli now:" \
      "  'Tuning is done. Sachin (p2) and Mauli (p3) can run now:" \
      "   open the notebook, T4 GPU, choose your job in cell 1, Run all.'" \
      "(If they already started, their runs continue by themselves.)" \
      "Keep this tab open: your end-to-end run (seed 42) continues now."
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
  e2e_after_p1 43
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
  e2e_after_p1 44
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
  merge
  step "Done"
  exit 0
  ;;
*) echo "JOB must be p1, p2, p3, p4 or merge"; exit 1 ;;
esac
touch "$TEAM/$JOB/DONE"
step "Finished $JOB (marked $TEAM/$JOB/DONE)"
left="$(for p in p1 p2 p3 p4; do [ -f "$TEAM/$p/DONE" ] || printf '%s ' "$p"; done)"
case "$JOB" in
  p1) tell="Manuj, please message Shalin: 'p1 is done.'" ;;
  p2) tell="Sachin, please message Shalin: 'p2 is done.'" ;;
  p3) tell="Mauli, please message Shalin: 'p3 is done.'" ;;
  *) tell="(Shalin's own job)" ;;
esac
say "$JOB FINISHED SUCCESSFULLY. $tell" "Still to finish: ${left:-none, so this machine merges everything now}"
merge_if_last
step "Done"
