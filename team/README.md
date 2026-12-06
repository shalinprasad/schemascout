# SchemaScout course experiments — split over four people

Shalin's Colab GPU quota ran out mid-run, so the remaining experiments are split over
four Google Colab accounts. Everyone runs **the same code version** (a git bundle) on
**the same inputs** (indexes and tuned weights copied from Shalin's shared Drive folder),
so the results fit together exactly. Each person writes only into their own folder,
`schemascout_runs/team/<job>/`, and Shalin merges everything at the end.

## Who runs what

| Job | Who | Machine | Runs | Rough time |
|---|---|---|---|---|
| `p1` | Person 1 | Colab **T4 GPU** | tune γ and k on BIRD train → publish `tuned.yaml` → end-to-end, seed 42 | 3.5–6 h |
| `p2` | Person 2 | Colab **T4 GPU** | step 3 retrieval on BIRD dev + bird_pooled (7 methods each), legacy-document runs → end-to-end, seed 43 | 4–6.5 h |
| `p3` | Person 3 | Colab **T4 GPU** | step 3 retrieval on SpiderUnion, E4 ablation (FK, join path, full, reranker), B5 CRUSH4SQL → end-to-end, seed 44 | 4–6.5 h |
| `p4` | Shalin | Colab, **CPU is enough** | B6 JAR on BIRD dev and SpiderUnion (a CPU solver; no LLM, no GPU quota needed) | 2–6 h |
| `merge` | Shalin | Colab, CPU | after all four: collect the runs, checks, missing-FK stats, error analysis, report | ~30 min |

The times are estimates before any measurement; cell 5 (preflight) times one real LLM call
on each GPU machine.

## Order and dependencies

```
p1: [tune γ, k ~2 h] ──publishes tuned.yaml──► [end-to-end seed 42]
                              │
p2: [retrieval: BIRD, pooled, legacy] ──waits──┴──► [end-to-end seed 43]
p3: [retrieval: Spider, E4, B5 CRUSH] ──waits──┴──► [end-to-end seed 44]
p4: [B6 JAR] (independent)
                                   all four done ──► merge (Shalin)
```

- **Everyone starts at the same time.** Only the end-to-end runs need γ and k.
- **p1 is the critical path:** the γ/k tuning gates three of the end-to-end runs, so
  Person 1 should start first and keep their Colab tab open.
- p2 and p3 **wait automatically** after their retrieval work: their job checks
  `team/p1/tuned.yaml` every minute and continues as soon as it is there and valid.
- Retrieval results do not depend on γ or k: retrieval runs have no SQL error yet (the
  error term is zero), and k = 3, 5, 10, 20 is set per evaluation. Their run files
  record the `tuned.yaml` they used (β, λ, hops, reranker).

## Setup Shalin does once

1. Put `schemascout.bundle` into `My Drive/schemascout_runs/code/` (create `code`).
2. Share `schemascout_runs` with persons 1–3 as **Editor** (they write into `team/`).
3. Send each person their folder from `data/team_send/` (their notebook + README).

## Rules for everyone

- Use **only your own notebook**: it already has your job and the code version set.
- Run the cells **one at a time** and read each output. Cell 5 must print
  `PREFLIGHT OK`; if it prints `PREFLIGHT FAILED`, stop and send Shalin the output.
- **Write nothing** in the shared folder by hand, and don't touch anyone else's
  `team/` folder.
- If Colab disconnects or hits its usage limit, reconnect later and run cells 1–6 again:
  finished runs are skipped and the LLM answers are cached, so nothing is lost.
- Never edit result files. Results come only from the scripts.
