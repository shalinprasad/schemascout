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

| Person | Job | Runtime | Start | What it runs |
|---|---|---|---|---|
| Manuj Jain | `p1` | T4 GPU | today | tune γ and k on BIRD train (~2 h), then end-to-end seed 42 |
| Sachin Mallick | `p2` | T4 GPU | any time | step 3 retrieval on BIRD dev + bird_pooled, legacy documents; waits for γ, k; end-to-end seed 43 |
| Mauli Patel | `p3` | T4 GPU | any time | step 3 retrieval on SpiderUnion, E4, B5 CRUSH4SQL; waits for γ, k; end-to-end seed 44 |
| Shalin | `p4` | CPU | today | B6 JAR on BIRD dev + SpiderUnion |

Rough times before any measurement: p1 3.5–6 h, p2 and p3 3–5 h, p4 2–6 h, merge ~30 min.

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
