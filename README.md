# SchemaScout

Agentic text-to-SQL for large enterprise schemas (300+ tables). SchemaScout ranks tables
from the **agent's state** — the question *q*, retrieved business rules *P* and the
rewritten SQL error *ê* — instead of the question alone, adds foreign-key structure, and
re-retrieves after a failed SQL attempt. Everything runs locally on a laptop CPU.

> Demo GIF: _to be recorded_ (`make demo`).

## The problem

An LLM cannot read a 300-table ERP schema at once, so something has to pick the 5 tables
it sees. Names are cryptic (`ar_inv_hdr`, `cust_rep_xref`), the right answer often needs a
table the question never mentions (a customer-tier table behind a "payment extension"
rule, a pure join table behind "commission"), and one missed table means wrong SQL.

## Results

All numbers are produced by scripts and live in **[docs/results.md](docs/results.md)**
(retrieval on BIRD dev pooled and the synthetic ERP, end-to-end EX, recovery rate,
bootstrap CIs, McNemar tests). Figures are in `results/figures/`.

## How it works

```
question ──► EvidenceProvider (BIRD evidence, or top business-rule chunks) = P
         ──► StateAwareRetriever   s(t) = cos(q,d_t) + β·cos(P,d_t) + γ·cos(ê,d_t)
         ──► FKScorer (+ λ·max neighbour score) ──► JoinPathExpander (bridge tables)
         ──► SQLGenerator (Qwen2.5-Coder 3B via Ollama) ──► SQLExecutor (SQLite, read-only)
         ──► ok? done : ErrorRewriter (error → ê) ──► retrieve again (max 3 calls)
```

See [docs/architecture.md](docs/architecture.md) and the full spec in [docs/spec.md](docs/spec.md).

## Quickstart (CPU only)

Requires Python 3.11 and [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5-coder:3b
make setup            # virtualenv + package
make data             # BIRD dev (about 350 MB download)
make all              # ERP db, splits, indexes, tuning, retrieval + e2e eval, report
make demo             # Streamlit app (replay mode works without Ollama)
```

Ask one question from the terminal:

```bash
.venv/bin/schemascout ask "Which customers with overdue invoices qualify for a payment extension?" --db erp
```

## Reproduce the numbers

```bash
make tune                              # β, λ on the BIRD tune split only
make eval CONFIG=configs/bird.yaml     # retrieval, BIRD test split
make eval CONFIG=configs/erp.yaml      # retrieval, 60 ERP questions
make e2e  CONFIG=configs/erp.yaml      # agent runs (hours on CPU; LLM calls cached)
make e2e  CONFIG=configs/bird.yaml
make report                            # docs/results.md, results/summary.csv, figures
```

Every run writes its config, config hash and git commit next to its results in
`results/runs/*.meta.json`.

## Project structure

```
configs/       default.yaml, bird.yaml, erp.yaml, tuned.yaml, ablations/ (one per method)
data/rules/    business-rules corpus (35 Markdown docs); other data/ is generated
eval/          erp_questions.jsonl (60 questions), samples/, splits/
src/schemascout/
  catalog/     loaders, SchemaCatalog, GoldTableExtractor, TableDocBuilder, ERPGenerator
  retrieval/   BM25 / dense / concat / state-aware retrievers, FK graph, reranker, pipeline
  rules/       RuleChunker, RuleRetriever, EvidenceProvider
  agent/       LLMClient, SQLGenerator, SQLExecutor, ErrorClassifier, ErrorRewriter, AgentGraph
  eval/        metrics, Stats, splits, Tuner, Reporter
  app/         CLI and Streamlit demo
scripts/       build_erp_db, build_index, make_splits, tune, run_retrieval, run_e2e, make_report, ask
tests/         pytest, small fixtures only
```

## Limitations

- The ERP database, business rules and question set are synthetic and were written for
  this project; they are a showcase, not a public benchmark.
- A 3B local model writes far weaker SQL than leaderboard systems; the point of the
  project is the retrieval comparison at equal generator and equal number of calls.
- The error weight γ is not tuned (retrieval-only runs have no SQL errors).

## Acknowledgements

BIRD, BGE (BAAI), Qwen2.5-Coder, Ollama, LangGraph. The idea grew out of a course project;
all code and numbers here are my own.

MIT license.
