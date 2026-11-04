# SchemaScout — Personal Project Build Spec

Nov 5, 2026 · @shalin

## 1. Overview

SchemaScout is a local, CPU-friendly agent that answers business questions over large enterprise databases (300+ tables). It finds the right tables using the question, retrieved business rules, and its own SQL errors, then writes and self-corrects SQL. The name is a placeholder; rename it freely.

**Resume pitch (one line):** Built an agentic text-to-SQL system with state-aware neural schema retrieval that finds the right tables in 300+ table ERP schemas, improving table coverage over BM25 and dense baselines and recovering missing tables from SQL errors; runs fully locally.

### Why this is a strong resume project

- It solves a real enterprise problem: LLMs cannot see a 300-table schema at once, and one missed table means wrong SQL.
- It ties to your background: ERP schemas (Prophet 21 at Epicor), enterprise systems at Honeywell, backend engineering.
- It shows the full AI-engineer stack: retrieval (BM25, dense, reranking, fusion), agents (LangGraph loop), evaluation with real metrics, and a working demo.
- It has measurable results you can quote in interviews (coverage@k, execution accuracy, recovery rate).

### Goals

1. Rank tables from the agent state (question + business-rule evidence + SQL error), not the question alone.
2. Expand along foreign keys so join tables are not missed.
3. Re-retrieve after a failed SQL attempt, so a missing table can be recovered.
4. Benchmark against BM25 and dense baselines on BIRD (public) and a synthetic ERP database (your own).
5. Ship a demo UI, a clean README with results, and a short write-up.
6. Run end to end on a laptop CPU; GPU only optional for speed.

### Success criteria

- Fused retriever beats dense-only coverage@5 on pooled BIRD dev.
- Error re-retrieval recovers missing tables on a measurable share of failed attempts.
- A live demo answers an ERP question in under 30 s on CPU with the small model.
- Public GitHub repo with one-command setup, results table and a demo GIF.

## 2. Scope decisions

This is a solo, CPU-first rebuild of the idea, written from scratch in your own repo. It keeps the research core (state-aware retrieval, error re-retrieval, FK structure) and adds what makes it a product: an ERP database, a business-rules corpus, and a demo.

| Topic | Course version | Personal version |
| --- | --- | --- |
| Team | 4 people, shared repo | Solo, your own repo |
| Evidence P_i | Hand-written BIRD evidence | BIRD evidence for benchmarks + retrieved business rules from your own docs corpus for the ERP demo |
| Databases | Pooled BIRD dev, SpiderUnion | Pooled BIRD dev (benchmark) + synthetic ERP, 300+ tables (showcase) |
| Generator | Qwen2.5-7B on GPU | Qwen2.5-Coder 3B on CPU by default; 7B optional on free Colab/Kaggle |
| End-to-end sample | 500 questions | 150 BIRD + 60 ERP questions |
| Published baselines | CRUSH4SQL, REaR/JAR | Dropped (optional stretch) |
| Deliverable | Course report | GitHub repo, demo app, blog post, resume bullets |

### Rules for keeping it yours

- Write all code yourself in a new repo; do not copy files from the team repo.
- Public datasets (BIRD, Spider) and open models are fine to use.
- If any idea or number came from team work, credit the course project in the README (one line), and only report numbers you produced yourself.
- Reuse your own earlier ERP prototype (BM25 + FK reranker, 15 questions) freely; it is yours.

### Non-goals

- Column-level retrieval, fine-tuning an LLM, production auth, writes to the database.
- Matching state-of-the-art BIRD leaderboard accuracy (a 3B local model will not; the point is the retrieval comparison).

## 3. Architecture

Indexes are built once offline; each question then runs a loop where retrieved rules and SQL errors reshape the table ranking. Everything runs locally.

```
OFFLINE (build once)                      ONLINE (agent loop per question)

Business rules (30–50 Markdown docs)      Question
        |                                     |
        v                                     v
Rule index (chunks, dense + BM25) ------> EvidenceProvider (top rule chunks = P_i)
                                              |
                                              v
Table indexes (BM25, dense, FK graph) --> StateAwareRetriever (fuse q, P, ê scores, top m) <----+
        ^                                     |                                                |
        |                                     v                                                |
SchemaCatalog (table docs + descriptions) FKScorer + JoinPathExpander (FK bonus, join path, top k)
        ^                                     |                                                |
        |                                     v                                                |
Databases (BIRD dev + 300-table ERP)      SQLGenerator (Qwen2.5-Coder via Ollama)              |
                                              |                                                |
                                              v                                                |
                                          SQLExecutor (SQLite, read-only)                      |
                                              |                                                |
                                              v                                                |
                                          Valid result? --no--> ErrorRewriter (error to ê) ----+
                                              |                 (next attempt, max 3 calls)
                                             yes
                                              v
                                          Answer + trace (shown in Streamlit demo)
```

The frozen-tables variant (for comparison) skips the error rewrite and regenerates with the same tables.

### 3.1 Fusion score

```latex
s(t) = \cos(E(q), E(d_t)) + \beta \cos(E(P), E(d_t)) + \gamma \cos(E(\hat{e}), E(d_t)) + \lambda \max_{u \in N(t)} s(u)
```

q = question, P = retrieved rules or BIRD evidence, ê = rewritten SQL error, N(t) = FK neighbours of t among the top m tables. Missing parts contribute 0.

## 4. Datasets

You need two public benchmarks (downloaded) and two things you build yourself (ERP database and business-rules corpus). The ERP set is what makes the demo memorable; BIRD is what makes the numbers credible.

| Dataset | Get it from | Size | Use |
| --- | --- | --- | --- |
| BIRD dev | [bird-bench.github.io](https://bird-bench.github.io) (dev set only) | 1,534 questions, 11 SQLite DBs, 75 tables pooled; about 1–2 GB | Main benchmark: retrieval on all, end-to-end on 150 |
| BIRD train | Same site (optional) | 9,428 questions, 69 DBs; large download | Tune β, γ, λ; skip if disk is tight and tune on a dev split instead |
| Spider dev | [yale-lily.github.io/spider](https://yale-lily.github.io/spider) | 1,034 questions, 81 tables | Harness sanity check |
| ERP database (build) | Your generator script | 300+ tables, SQLite | Showcase and demo |
| Business-rules corpus (write) | Markdown files you write | 30–50 short docs | Retrieved evidence P_i for ERP questions |
| ERP question set (write) | JSONL you write | 60 questions with gold SQL | ERP evaluation and demo script |

### 4.1 BIRD preparation

- [ ] Download and unzip dev; keep `dev.json`, `dev_tables.json`, `dev_databases/`.
- [ ] Extract gold tables from gold SQL with sqlglot; spot-check 30 by hand.
- [ ] Build one pooled catalog: table ids as `db_id.table_name` so 75 tables share one index.
- [ ] Load column descriptions from each DB's `database_description/*.csv`.
- [ ] Fix a random seed and save the 150-question end-to-end sample ids to a file (stratified by number of gold tables).
- [ ] Split remaining dev into tune (30%) and test (70%) if you skip BIRD train.

### 4.2 Synthetic ERP database (build)

Model it on a distribution ERP like Prophet 21, with names as cryptic as real ones.

- Modules (about 15–25 tables each): customers (`cust_mst`), sales orders (`so_hdr`, `so_line`), invoices and AR (`ar_inv_hdr`, `ar_inv_line`, `ar_pmt`), inventory (`inv_mst`, `inv_loc`, `inv_txn`), purchasing (`po_hdr`, `po_line`, `vend_mst`), pricing and discounts, shipping, returns (RMA), general ledger, HR and sales reps, service (field service), lookups.
- Cross-reference join tables with no question words: `cust_rep_xref`, `item_vend_xref`.
- Look-alike traps: `cust_mst_bak`, `stg_ar_inv_hdr`, `tmp_so_hdr`, archived year tables.
- Declared FKs for most tables; leave a few undeclared on purpose (real ERPs do this).
- Rows with Faker, fixed seed: about 2k customers, 20k orders, 50k lines, enough for non-trivial results.
- Store a data dictionary (one description per table and column) as JSON.

### 4.3 Business-rules corpus (write)

- 30–50 short Markdown docs: credit policy, payment-extension eligibility, discount tiers, return windows, rep commission rules, dormant-customer definition, inventory reorder rules.
- Each rule should point to data the question does not name. Example: "Extension eligibility: account open 2+ years and tier Gold or Silver" points to `cust_mst.open_dt` and `cust_tier`.
- Chunk by heading; each chunk gets an id.

### 4.4 ERP question set (write)

- 60 questions: 20 one-table, 25 two-table, 15 three-plus-table; at least 20 need a business rule; at least 10 need a pure join table.
- Per question: `qid`, question, gold SQL, gold tables (auto-extracted), gold rule ids, notes.
- Run every gold SQL and check it returns a non-empty, sensible result.

## 5. Environment setup

A laptop with 16 GB RAM and about 20 GB free disk is enough; 8 GB RAM works with the 1.5B model. No GPU is required.

### 5.1 Hardware guide

| Your machine | Generator to use | Speed per SQL (approx.) |
| --- | --- | --- |
| 8 GB RAM, CPU only | `qwen2.5-coder:1.5b` | a few seconds |
| 16 GB RAM, CPU only | `qwen2.5-coder:3b` (default) | 5–15 s |
| Apple M-series, 16 GB+ | `qwen2.5-coder:7b` | 5–10 s |
| Free Colab/Kaggle T4 | `qwen2.5-coder:7b` | 2–5 s |

### 5.2 Install steps

1. Install Python 3.11, Git and VS Code (extensions: Python, Jupyter, Ruff).
2. Install [Ollama](https://ollama.com), then pull models:

   ```bash
   ollama pull qwen2.5-coder:3b
   ollama pull qwen2.5-coder:1.5b   # fallback
   ```
3. Create the repo and environment:

   ```bash
   mkdir schemascout && cd schemascout && git init
   python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -U pip
   ```
4. Install packages:

   ```bash
   pip install bm25s sentence-transformers faiss-cpu sqlglot networkx \
     langgraph langchain-ollama pydantic pyyaml typer rich \
     pandas numpy scipy faker streamlit pytest ruff
   ```
5. Download embedding and reranker models once (cached by Hugging Face):
   - `BAAI/bge-small-en-v1.5` (fast on CPU, default) and `BAAI/bge-base-en-v1.5` (better, slower).
   - `BAAI/bge-reranker-base` (optional; it hurt in the course runs, so keep it as an ablation).
6. Smoke test: embed 5 strings, run one `ollama run qwen2.5-coder:3b "SELECT 1"`, open a BIRD SQLite file.
7. Freeze versions: `pip freeze > requirements.txt`; commit.

### 5.3 Optional GPU (speed only)

- Colab: install the official "Colab" extension by Google in VS Code, open a notebook, Select Kernel → Colab → New Colab Server → T4.
- Kaggle Notebooks: free weekly GPU quota after phone verification.
- In a GPU notebook: clone the repo, install Ollama, pull the 7B model, run `scripts/run_e2e.py`, copy `results/` to Drive.

## 6. Repository layout and classes

Seven packages behind one retriever interface, so every method runs through the same evaluation code and the demo can switch methods from a dropdown.

```
schemascout/
  configs/              # default.yaml, bird.yaml, erp.yaml, ablations/*.yaml
  data/                 # downloads + generated (git-ignored)
    bird/  spider/  erp/  rules/
  indexes/              # built indexes per config hash (git-ignored)
  eval/                 # erp_questions.jsonl, samples/, splits/
  results/              # runs/*.jsonl, summary.csv, figures/
  src/schemascout/
    catalog/  retrieval/  rules/  agent/  eval/  app/  utils/
  scripts/              # build_erp_db.py, build_index.py, run_retrieval.py,
                        # run_e2e.py, make_report.py, ask.py
  tests/
  docs/                 # architecture.md, results.md, demo.gif
  README.md  pyproject.toml  requirements.txt  Makefile
```

### 6.1 `catalog` (schemas and tables)

| Class | Responsibility | Key methods |
| --- | --- | --- |
| `BirdLoader` | Load questions, gold SQL, evidence, DB paths | `load(split) -> list[Example]` |
| `ErpLoader` | Load ERP questions and data dictionary | `load() -> list[Example]` |
| `ERPGenerator` | Build the 300+ table SQLite DB with Faker, FKs, look-alikes | `build(path, seed)` |
| `SchemaCatalog` | All tables in a pooled index: columns, types, FKs, descriptions, samples | `tables()`, `fk_edges()`, `db_of(t)` |
| `GoldTableExtractor` | Gold tables from gold SQL (sqlglot, alias-safe) | `extract(sql) -> set[str]` |
| `TableDocBuilder` | Text per table: name, split identifiers, columns, descriptions, FK neighbours, sample values | `build(t, opts) -> str` |

### 6.2 `retrieval`

| Class | Responsibility | Key methods |
| --- | --- | --- |
| `BaseTableRetriever` | Interface for all methods | `rank(state, k) -> list[ScoredTable]` |
| `BM25TableRetriever` | Baseline (bm25s, identifier splitting) | `build()`, `rank()` |
| `DenseTableRetriever` | BGE bi-encoder, cached table vectors | `build()`, `rank()` |
| `ConcatEvidenceRetriever` | Control: q + evidence as one string | `rank()` |
| `StateAwareRetriever` | Main method: separate embeddings of q, P, ê fused with β, γ | `score()`, `rank()` |
| `CrossEncoderReranker` | Optional rerank of top m | `rerank()` |
| `FKGraph` | NetworkX graph of tables | `neighbors()`, `shortest_path()` |
| `FKScorer` | Add λ · best neighbour score | `rescore()` |
| `JoinPathExpander` | Add shortest FK path between top tables if unconnected | `expand()` |

### 6.3 `rules` (business-rule evidence)

| Class | Responsibility | Key methods |
| --- | --- | --- |
| `RuleChunker` | Split Markdown rules by heading, assign ids | `chunk(files)` |
| `RuleRetriever` | Dense (+ BM25 hybrid) search over rule chunks | `retrieve(q, k) -> list[RuleChunk]` |
| `EvidenceProvider` | P_i: BIRD evidence, or top rule chunks for ERP | `get(example) -> str` |

### 6.4 `agent`

| Class | Responsibility | Key methods |
| --- | --- | --- |
| `LLMClient` | Ollama wrapper, temperature 0, disk cache | `complete(prompt)` |
| `SQLGenerator` | Prompt with question, evidence, DDL of k tables; extract SQL | `generate(state, tables)` |
| `SQLExecutor` | SQLite read-only (`mode=ro`), timeout, row cap | `execute(sql, db)` |
| `ErrorClassifier` | ok / no-such-column / no-such-table / empty / syntax / timeout | `classify(result)` |
| `ErrorRewriter` | Error to retrieval query ê | `rewrite(sql, result)` |
| `AgentGraph` | LangGraph loop, max 3 generator calls; modes re-retrieve or frozen | `run(example, mode) -> Trajectory` |

### 6.5 `eval`

| Class | Responsibility | Key methods |
| --- | --- | --- |
| `RetrievalMetrics` | recall@k, coverage@k, MRR, tables sent | `compute()` |
| `ExecutionMetrics` | EX (result-set match, order-insensitive unless ORDER BY) | `compute()` |
| `RecoveryMetrics` | Share of failed attempts where re-retrieval added a missing gold table | `compute()` |
| `Stats` | Paired bootstrap CIs, McNemar | `bootstrap()`, `mcnemar()` |
| `Tuner` | Grid search β, γ, λ on the tune split | `search()` |
| `Reporter` | summary.csv, Markdown results table, plots | `write()` |

### 6.6 `app` and `utils`

| Class | Responsibility |
| --- | --- |
| `StreamlitApp` | Demo UI (section 10) |
| `CLI` (Typer) | `schemascout ask "..." --db erp --method state_aware` |
| `Config` (Pydantic) | Load YAML, compute config hash |
| `Tracer` | JSONL trace per question: state, rankings, SQL, errors, timings |

## 7. Data models, config and prompts

Everything is typed with Pydantic and keyed by `qid`, so retrieval runs, agent traces and metrics join cleanly.

### 7.1 Data models

| Model | Fields |
| --- | --- |
| `Example` | `qid`, `source` (bird / erp), `db_id`, `question`, `evidence`, `gold_sql`, `gold_tables`, `gold_rule_ids`, `n_gold`, `has_join_table`, `difficulty` |
| `Table` | `id` (`db.table`), `columns[name, type, desc, samples]`, `pk`, `fks`, `description`, `doc` |
| `RuleChunk` | `rule_id`, `title`, `text`, `source_file` |
| `State` | `question`, `evidence`, `error_query`, `step` |
| `ScoredTable` | `table_id`, `score`, `parts{q, p, e}`, `fk_bonus`, `rank` |
| `ExecResult` | `sql`, `columns`, `rows`, `error_type`, `error_msg`, `ms` |
| `Attempt` | `step`, `state`, `ranking`, `tables_sent`, `sql`, `result` |
| `Trajectory` | `qid`, `method`, `mode`, `attempts`, `final_sql`, `ex`, `n_calls`, `total_ms` |

### 7.2 Agent state (LangGraph)

```python
class AgentState(TypedDict):
    example: Example
    evidence: str
    error_query: str
    step: int
    ranking: list[ScoredTable]
    tables_sent: list[str]
    sql: str | None
    result: ExecResult | None
    attempts: list[Attempt]
```

Nodes: `get_evidence` → `retrieve` → `structure` (FK score + expansion) → `generate` → `execute` → conditional edge: done, or `rewrite_error` → `retrieve`.

### 7.3 Config (`configs/default.yaml`)

```yaml
dataset: bird_dev_pooled      # or erp
retriever: state_aware        # bm25 | dense | concat_evidence | state_aware
embed_model: BAAI/bge-small-en-v1.5
table_doc: {descriptions: true, samples: 3, fk_neighbors: true}
fusion: {beta: 0.5, gamma: 0.5}   # tuned later
structure: {fk_lambda: 0.2, join_path: true}
rerank: {enabled: false, model: BAAI/bge-reranker-base, depth: 20}
k: 5
m: 20
agent: {max_calls: 3, mode: re_retrieve}  # or frozen
llm: {model: qwen2.5-coder:3b, temperature: 0, timeout_s: 120}
exec: {timeout_s: 10, max_rows: 1000}
seed: 42
```

### 7.4 Prompts (keep fixed across methods)

**SQL generation**

````
You write SQLite queries. Use only the tables and columns below.

Schema:
{ddl_of_k_tables}

Business rules / evidence:
{evidence}

Question: {question}
{previous_attempt_block}
Return only the SQL in a ```sql block.
````

`previous_attempt_block` (only in frozen mode and for the generator, never the retriever): the last SQL and its error.

**Error rewrite rules (no LLM needed)**

| Error | ê (retrieval query) |
| --- | --- |
| `no such column: X` | X split into words + the clause it appeared in |
| `no such table: X` | X split into words + columns referenced through it |
| Empty result | Literal values and columns in the WHERE clause |
| Syntax error | Skip re-retrieval; regenerate with same tables |

## 8. Build plan

Six phases of roughly one week each at 8–10 hours a week. Each phase ends with something you can show, so you can stop early and still have a resume-worthy project after phase 4.

### Phase 0: Setup (2–3 hours)

- [ ] Create GitHub repo `schemascout`, MIT license, `.gitignore` for data, indexes, `.venv`.
- [ ] Install everything in section 5; pass the smoke test.
- [ ] `pyproject.toml`, Ruff, pytest, a `Makefile` with `setup`, `index`, `eval`, `demo`.
- [ ] Download BIRD dev and Spider dev.

### Phase 1: Catalog and baselines (week 1)

- [ ] `BirdLoader`, `GoldTableExtractor` (+ tests on 30 hand-checked questions).
- [ ] `SchemaCatalog` pooled over 75 BIRD tables; `TableDocBuilder` with identifier splitting (`AvgScrMath` → avg scr math).
- [ ] `BM25TableRetriever`, `DenseTableRetriever` with cached vectors.
- [ ] `RetrievalMetrics` (recall@k, coverage@k, MRR) and `scripts/run_retrieval.py`.
- [ ] First results table: BM25 vs dense, with and without descriptions. **Demo-able:** a notebook showing ranked tables per question.

### Phase 2: State-aware retrieval (week 2)

- [ ] `ConcatEvidenceRetriever` (control) and `StateAwareRetriever` (fusion).
- [ ] `Tuner`: grid β, γ in {0, 0.25, 0.5, 0.75, 1.0} on the tune split only.
- [ ] `FKGraph`, `FKScorer`, `JoinPathExpander`; grid λ in {0, 0.1, 0.2, 0.3}.
- [ ] Results by number of gold tables; bootstrap CIs.
- [ ] **Demo-able:** the RQ1 result (fusion vs concat vs dense) in the README.

### Phase 3: ERP database and rules (week 3)

- [ ] `ERPGenerator`: 300+ tables, FKs, look-alikes, Faker rows, data dictionary.
- [ ] Write 30–50 business-rule docs; `RuleChunker`, `RuleRetriever`, `EvidenceProvider`.
- [ ] Write 60 ERP questions with gold SQL; verify each runs.
- [ ] Run all retrievers on ERP; record coverage. **Demo-able:** "BM25 finds all tables for X%, SchemaScout for Y%".

### Phase 4: Agent loop (week 4)

- [ ] `LLMClient` with disk cache; `SQLGenerator` with the fixed prompt; `SQLExecutor` read-only.
- [ ] `ErrorClassifier`, `ErrorRewriter` + unit tests for each error type.
- [ ] `AgentGraph` in LangGraph, modes `re_retrieve` and `frozen`.
- [ ] Pilot: 30 ERP questions end to end on CPU. **Demo-able:** CLI `ask` command with a printed trace.

### Phase 5: End-to-end evaluation (week 5)

- [ ] `ExecutionMetrics`, `RecoveryMetrics`, McNemar.
- [ ] Runs: dense vs SchemaScout, frozen vs re-retrieve, on 150 BIRD + 60 ERP (overnight on CPU, or Colab/Kaggle).
- [ ] Error analysis: label 30 failures (missed table, wrong join, wrong column, model error).
- [ ] `Reporter`: final results table and 2–3 plots in `docs/results.md`.

### Phase 6: Demo and polish (week 6)

- [ ] Streamlit app (section 10); record a 60-second demo GIF.
- [ ] README (section 11), architecture diagram, one-command quickstart.
- [ ] Write a short blog post (Medium or LinkedIn) with the key result.
- [ ] Update resume and LinkedIn; pin the repo.

### Engineering checklist (throughout)

- [ ] Unit tests for extractor, retrievers, metrics, error rewriter; CI with GitHub Actions on push.
- [ ] Every run saves config + hash + git commit with its results.
- [ ] No data or model files committed; scripts download them.
- [ ] Type hints and docstrings on public classes.

## 9. Evaluation

Three numbers carry the story: coverage@5 (did we find every needed table), EX (is the answer right), and recovery rate (did a failed attempt bring in the missing table). Fill the tables below with your own runs only.

### 9.1 Metrics

| Metric | Definition | Needs LLM? |
| --- | --- | --- |
| Recall@k | Share of gold tables in top k | No |
| Coverage@k | Share of questions with all gold tables in top k (main retrieval metric) | No |
| MRR | Mean reciprocal rank of gold tables | No |
| Tables sent | Average tables in the prompt | No |
| EX | Result set equals gold result | Yes |
| Recovery rate | Failed first attempts where re-retrieval added a missing gold table | Yes |
| Latency | Seconds per question (p50, p95) on your laptop | Yes |

### 9.2 Experiments

| ID | Comparison | Question answered |
| --- | --- | --- |
| X1 | BM25 vs dense, with/without descriptions | How much does neural retrieval help on cryptic names? |
| X2 | Dense vs concat evidence vs fused (state-aware) | Does evidence help retrieval, and is fusion better than concatenation? |
| X3 | X2 best ± FK score ± join-path expansion | Does structure still help, especially for 3+ table questions? |
| X4 | Frozen tables vs re-retrieval after error, same number of calls | Do SQL errors recover missing tables and raise EX? |
| X5 | Dense pipeline vs full SchemaScout, end to end | Final effect on EX |
| X6 (optional) | 3B vs 7B generator; with vs without reranker | Sensitivity |

Run X1–X3 on all of BIRD dev and all ERP questions (CPU, minutes). Run X4–X5 on 150 BIRD + 60 ERP.

### 9.3 Results to fill

| Method | BIRD C@5 | BIRD C@10 | ERP C@5 | ERP C@10 | BIRD EX | ERP EX |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 |  |  |  |  |  |  |
| Dense |  |  |  |  |  |  |
| Dense + concat evidence |  |  |  |  |  |  |
| State-aware fusion |  |  |  |  |  |  |
| + FK score + join path |  |  |  |  |  |  |
| + error re-retrieval (full) |  |  |  |  |  |  |

Also report: coverage by number of gold tables (1 / 2 / 3+), recovery rate, 95% bootstrap CIs, and McNemar p-values for EX against dense.

## 10. Demo app and showcase

The demo runs on a laptop with no GPU: retrieval is instant and the 3B model writes SQL in seconds. A replay mode shows saved traces so a live demo never fails.

### 10.1 Streamlit app layout

1. Sidebar: database (ERP / BIRD), method (BM25, dense, SchemaScout), k, live vs replay.
2. Question box with 5 preset example questions.
3. Panel "Evidence found": retrieved business-rule chunks with ids.
4. Panel "Tables chosen": ranked tables with score parts (question / evidence / error) and FK bonus; gold tables highlighted when the question is from the eval set.
5. Panel "SQL attempts": each attempt's SQL, error, the rewritten error query, and the newly added table.
6. Panel "Answer": result table and EX check against gold.
7. Tab "Results": the results table and plots from `docs/results.md`.

### 10.2 Demo script (2 minutes)

1. Show the ERP schema size: 300+ tables with names like `ar_inv_hdr`, `cust_rep_xref`.
2. Ask: "Which customers with overdue invoices qualify for a payment extension?"
3. BM25 misses the customer tier table; SchemaScout pulls the extension rule and finds it.
4. Show a question where attempt 1 fails with `no such column`, re-retrieval adds the missing table, attempt 2 succeeds.
5. Close on the results table.

### 10.3 Showcase assets

- [ ] 60-second GIF or video at the top of the README.
- [ ] Architecture diagram (export section 3's diagram) in `docs/`.
- [ ] Optional hosting: Hugging Face Spaces (Streamlit) in replay mode only, since free hosting has no LLM runtime.
- [ ] LinkedIn post with the GIF and one headline number.

## 11. Resume, README and interview prep

Fill the brackets only with numbers from your own runs; interviewers will ask how you got each one.

### 11.1 Resume entry (draft)

**SchemaScout — Agentic Text-to-SQL for Large Enterprise Schemas** | Python, LangGraph, sentence-transformers, FAISS, Ollama, SQLite

- Built an agentic text-to-SQL system that retrieves tables from the agent's state (question, retrieved business rules, SQL errors) across a 300+ table ERP schema, raising full table coverage@5 from [X]% (BM25) to [Y]%.
- Designed score-fusion retrieval and foreign-key join-path expansion, improving coverage on 3+ table questions by [Z] points over dense retrieval on pooled BIRD (1,534 questions).
- Implemented error-driven re-retrieval that recovered missing tables in [R]% of failed SQL attempts, lifting execution accuracy by [E] points at equal LLM calls.
- Shipped a fully local (CPU) Streamlit demo and evaluation harness with bootstrap CIs and McNemar tests.

### 11.2 README outline

1. Title, one-line pitch, demo GIF.
2. The problem in 3 sentences, with the `frpm` / `cust_rep_xref` example.
3. Results table (section 9.3) and the coverage-by-gold-tables plot.
4. How it works: architecture diagram + the fusion formula.
5. Quickstart: `make setup && make index && make demo` (CPU only).
6. Reproduce the numbers: `make eval CONFIG=configs/bird.yaml`.
7. Project structure.
8. Limitations and next steps.
9. Acknowledgements: BIRD, Spider, BGE, Qwen; one line crediting the course project the idea grew from.

### 11.3 Interview talking points

- Why BM25 fails on enterprise schemas (abbreviated names) and why dense retrieval helps.
- Why concatenating evidence into the query can let one long part dominate, and how fusion avoids it.
- Why an off-the-shelf cross-encoder hurt multi-table recall (it promotes one strong table over the join partners).
- Why fixing SQL with the same tables cannot recover a missing table, and how error re-retrieval does.
- Trade-offs: CPU-only design, 3B vs 7B, caching, evaluation honesty (tune split vs test split).
- How this maps to real ERP work (Prophet 21 schemas, data warehouses with staging and backup tables).

## 12. Risks, fallbacks and open questions

The biggest risks are time and a weak small model; both have fallbacks that keep the retrieval story intact.

| Risk | Fallback |
| --- | --- |
| No time for the full plan | Stop after phase 4: retrieval results + working agent + CLI is already resume-worthy |
| 3B model writes poor SQL | Report retrieval metrics as the main result; run X4–X5 with 7B on free Colab/Kaggle |
| CPU runs too slow | Cache all LLM calls, run overnight, cut to 100 BIRD questions |
| Few informative SQL errors | Add an LLM self-check ("which table is missing?") as a second signal; report separately |
| Synthetic ERP looks too easy | Add more look-alikes, undeclared FKs, and questions that need rules |
| BIRD evidence names columns directly | Also test with rules retrieved by similarity (ERP set does this by design) |
| BIRD download or disk issues | Use dev only; skip train and tune on a dev split |
| Overlap with the course project | Separate repo, own code, own numbers, credit line in README |

### Open questions

- [ ] Final project name (SchemaScout is a placeholder).
- [ ] Your laptop's RAM and chip, to fix the default model.
- [ ] Target finish date (for example, before internship applications in January).
- [ ] Whether to publish the ERP generator and question set as a small public benchmark (good extra resume line).
