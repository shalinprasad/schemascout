# SchemaScout course experiments: one shared Colab notebook, four people

Shalin's Colab GPU quota ran out mid-run, so the remaining experiments run on four Google
accounts. There is **one notebook** that carries the code and the tuned weights inside
itself, and one **shared drive, `schemascout_team`** (Shalin's UMass account; the three
others are Content managers). Everyone picks a job and presses **Run all** once. Nobody
sends files or types numbers: the jobs pass the baton through the shared drive, and the
one that finishes last merges everything.

Make the notebook: `python team/make_notebooks.py` after committing; it writes
`data/team_send/schemascout_team.ipynb` (the code of HEAD inside, as a git bundle).

## Who runs what

| Job | Runtime | What it runs |
|---|---|---|
| `p1` | T4 GPU | tune γ and k on BIRD train, then end-to-end seed 42 (done) |
| `p2` | T4 GPU | step 3 retrieval on BIRD dev, budget + legacy documents |
| `p3` | T4 GPU | step 3 retrieval on SpiderUnion, E4, B5 CRUSH4SQL |
| `p4` | CPU | B6 JAR on BIRD dev + SpiderUnion |
| `p5` | T4 GPU | part of p2: bird_pooled retrieval, budget + legacy documents |
| `p6` | T4 GPU | part of p2: end-to-end seed 43 |
| `p7` | T4 GPU | part of p3: end-to-end seed 44 |

p2 and p3 were split on 2026-12-07 to finish sooner: p5, p6 and p7 save their run files
into the parent's `runs` folder and write `PART_DONE`; the parent's `DONE` is written when
every part of the group is done (p2: p2, p5, p6; p3: p3, p7). Everyone works in their own
copy of the notebook (File → Save a copy in Drive): Colab turns Run all off in a
notebook several people can edit.

## How the baton passes (scripts/team_run.sh)

```
schemascout_team/
  base/bird_train_tune.json   scripts/tune.py trials (β, λ, hops), for the report
  p1/tuned.yaml               written by p1's tuning: β, λ, hops, reranker + γ, k
  pN/runs, pN/tuning          each job's results, saved as each run finishes
  pN/DONE                     written when job pN has finished everything
  schemascout_results.zip     the merged results (checks, analysis, report)
```

- Only the end-to-end runs need γ and k. Retrieval never uses them (no SQL error yet, so
  the error term is zero; k = 3, 5, 10, 20 is set per evaluation), so p2 and p3 start at
  once with `configs/tuned_base.yaml` (β 0.25, λ 0.1, hops 3, reranker on).
- After their retrieval runs, p2 and p3 check `p1/tuned.yaml` every minute and start the
  end-to-end run once `course_checks.py tuned` passes on it (γ and k present).
- After its own work each job writes `pN/DONE`. If all four are done, it merges: copies
  every person's runs (refusing duplicate file names), checks, missing FKs, error
  analysis, report, `schemascout_results.zip`. Two jobs ending together both write
  `MERGE_CLAIM`, wait two minutes, and only the name left in it merges.
- A disconnect or usage limit loses nothing: Run all again skips finished runs.
- `JOB=merge` repeats the merge by hand if ever needed.

Colab sees changes another machine makes on the shared drive after a short delay; the
waits and the merge allow for that. Bring `schemascout_results.zip` to the laptop for the
final report.
