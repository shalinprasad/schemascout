# SchemaScout course experiments: one shared Colab notebook, four people

Shalin's Colab GPU quota ran out mid-run, so the remaining experiments run on four Google
accounts. There is **one notebook**, shared from Shalin's Colab. It carries the code and
the tuned weights inside itself and downloads the public datasets, so nobody needs any
files or a shared folder. Everyone picks a job, presses **Run all**, and sends Shalin the
results zip their browser downloads at the end. Shalin merges the four zips.

Make the notebook: `python team/make_notebooks.py` after committing; it writes
`data/team_send/schemascout_team.ipynb` (the code of HEAD inside, as a git bundle).

## Who runs what

| Job | Who | Runtime | Round 1 (start now, all in parallel) | Round 2 |
|---|---|---|---|---|
| `p1` | Person 1 | T4 GPU | tune γ and k on BIRD train (~2 h), then end-to-end seed 42 | — |
| `p2` | Person 2 | T4 GPU | step 3 retrieval on BIRD dev + bird_pooled, legacy documents | end-to-end seed 43 |
| `p3` | Person 3 | T4 GPU | step 3 retrieval on SpiderUnion, E4 ablation, B5 CRUSH4SQL | end-to-end seed 44 |
| `p4` | Shalin | CPU | B6 JAR on BIRD dev + SpiderUnion | — |
| `merge` | Shalin | CPU | after everything: checks, missing FKs, error analysis, report | — |

Rough times before any measurement: p1 3.5–6 h, p2 and p3 1–3 h in round 1 and 1.5–3 h
in round 2, p4 2–6 h, merge ~30 min.

## Order and dependencies

```
p1: [tune γ, k] ──► Shalin types γ, k into cell 1 ──► p2, p3: Run all again (round 2)
    └─► [end-to-end seed 42]
p2: [round 1 retrieval] ........................ [round 2: end-to-end seed 43]
p3: [round 1 retrieval, E4, B5] ................ [round 2: end-to-end seed 44]
p4: [B6 JAR]
                                        all zips in ──► merge
```

Only the end-to-end runs need γ and k. Retrieval never uses them (no SQL error yet, so
the error term is zero; k = 3, 5, 10, 20 is set per evaluation), so round 1 starts at
once. Every retrieval run uses `configs/tuned_base.yaml` (β 0.25, λ 0.1, hops 3,
reranker on, from scripts/tune.py on BIRD train), the same file in both rounds, so round
2 skips them instead of redoing them.

## Steps

**Shalin, once:** upload `data/team_send/schemascout_team.ipynb` to Colab (File → Upload
notebook) and share it with the three people (Share → their emails → Viewer is enough).

**Each person:**
1. Open the shared notebook. `Runtime → Change runtime type → T4 GPU` (p4: CPU).
2. Cell 1: choose your job. Leave GAMMA and K empty.
3. `Runtime → Run all`; allow access to **your own** Drive. Results are kept in
   `My Drive/schemascout_<job>/`, so after a disconnect or a usage limit, Run all again:
   finished work is skipped.
4. The preflight (cell 5) stops the run if anything is wrong (no GPU, wrong code, failing
   tests, or Qwen too slow or not fully on the GPU). Send Shalin a screenshot.
5. At the end the browser downloads `schemascout_<job>_results.zip`. Send it to Shalin.

**Round 2:** person 1's run prints γ and k (also in their zip, `tuned.yaml`). Shalin types
them into GAMMA and K in cell 1 and saves. Persons 2 and 3 reload the notebook, choose
their job again and Run all: the end-to-end run starts; then they send the new zip.

**Merge (Shalin):** put the four zips in `My Drive/schemascout_runs/team_zips/`, open the
notebook, choose `merge`, Run all. Older runs with the same names are moved to
`results/runs_superseded/`, never overwritten. The result is
`schemascout_runs/schemascout_results.zip` for the laptop.
