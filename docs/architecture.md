# Architecture

## Data flow

```
OFFLINE                                         ONLINE (per question)
scripts/build_erp_db.py  -> data/erp/erp.sqlite     AgentGraph (LangGraph)
                            data/erp/data_dictionary   get_evidence  EvidenceProvider -> P
scripts/build_index.py   -> indexes/<hash>/            retrieve      RetrievalPipeline.rank
                            catalog.json               structure     FKScorer + JoinPathExpander
                            table_vectors.npy          generate      SQLGenerator (fixed prompt)
scripts/make_splits.py   -> eval/splits, samples       execute       SQLExecutor (read-only)
scripts/tune.py          -> configs/tuned.yaml         rewrite_error ErrorRewriter -> ê
```

`indexes/<hash>` is keyed by `Config.index_hash()` (dataset, encoder, table-doc options),
so changing any of them builds a new index instead of reusing a stale one.

## Configs

Every script merges, in order: `configs/default.yaml` → dataset config (`bird.yaml` /
`erp.yaml`) → `configs/tuned.yaml` (written by `tune.py`) → one method file from
`configs/ablations/`. A method is therefore *only* a set of config switches, and all
methods share table documents, k, encoder and generator.

| Method (results row) | Ablation file |
| --- | --- |
| BM25 | `bm25.yaml` |
| Dense | `dense.yaml` |
| Dense + concat evidence | `concat_evidence.yaml` |
| State-aware fusion | `state_aware.yaml` |
| + FK score + join path | `full.yaml` |
| + error re-retrieval | `full.yaml` with `agent.mode: re_retrieve` |

## Implementation decisions to review

These are choices the spec leaves open, made while building. Each is easy to change.

1. **Table documents cap FK neighbours** (`table_doc.max_neighbors: 8`, outgoing FKs first).
   Without the cap, hub tables such as `cust_mst` list 40+ incoming FKs, which drowns
   the rest of the document and exceeds bge-small's 512-token input.
2. **Join-path expansion** connects each top-k table to the highest-ranked table of the
   same database via the shortest FK path of at most `structure.max_path_hops` (3)
   edges. Added tables are sent in addition to k; "tables sent" is reported.
3. **MRR** is the mean over gold tables of 1/rank in the top-m ranking (0 if absent),
   then averaged over questions.
4. **Pooled BIRD execution**: tables are retrieved from the pooled 75-table index, and
   the SQL is executed on the question's own database (as if the user picked the DB).
5. **Splits**: the 150-question e2e sample is drawn first (stratified by 1/2/3+ gold
   tables), then the rest is split 30% tune / 70% test. Retrieval is reported on test.
   ERP is never used for tuning.
6. **Tuning**: β first (state-aware, no structure), then λ with join path on, both on
   coverage@5 of the tune split; ties go to the smaller weight. γ stays at its default.
7. **Rule retrieval** fuses dense and BM25 rankings with reciprocal rank fusion (60);
   top `rules.k` = 3 chunks become P for ERP questions.
8. **Re-retrieve mode on syntax errors**: following spec 7.4, re-retrieval is skipped and
   the generator is called again with the same tables. Because the previous-attempt
   block is only shown in frozen mode, that prompt is identical and (temperature 0)
   returns the same SQL; the cached call costs nothing but cannot fix the error.
9. **EX** treats rows as multisets unless the gold SQL has a top-level ORDER BY;
   floats are compared at 6 decimals; column names are ignored.
10. **Ollama context**: `llm.num_ctx: 8192` (the default is too small for 5 tables of DDL
    plus evidence) and `llm.max_tokens: 512`.

## Where the runs were done

Retrieval runs and tuning ran on the laptop CPU. End-to-end agent runs (X4, X5) and the
BIRD reranker run (X6) ran on a Google Colab T4 GPU (`notebooks/colab_e2e.ipynb`), with
the same commit, data (ERP md5 checked), indexes and package versions; Ollama used the GPU,
the bi-encoder stayed on CPU. The ERP reranker run ran on the laptop CPU.

## ERP database

`ERPGenerator` (seeded) builds 307 tables: 50 core tables with coherent data
(2,000 customers, 20,000 orders, ~50k order lines, invoices, payments, shipments,
returns, POs, GL, field service), ~180 auxiliary tables with generic rows, and look-alike
traps (`*_bak`, `stg_*`, `tmp_*`, `*_2019`–`*_2022` archives, `aud_*` audit tables).
A few FKs are left undeclared on purpose (`so_hdr.rep_id`, `inv_txn.whse_cd`,
`svc_ord.tech_id`, `svc_labor.tech_id`, ...). The reporting date is 2026-06-30.

The business rules (`data/rules/`, 35 docs) and the 60 questions
(`scripts/authoring/erp_questions_src.py` → `eval/erp_questions.jsonl`) were written
for this project; `scripts/check_erp_questions.py` runs every gold query and checks the
question mix (20 / 25 / 15 by gold tables, ≥ 20 needing a rule, ≥ 10 needing a join table).
