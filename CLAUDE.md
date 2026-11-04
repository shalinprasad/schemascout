# SchemaScout — instructions for Claude Code

## What this project is
SchemaScout is an agentic text-to-SQL system for large enterprise schemas (300+ tables).
It ranks tables from the agent's state — question q, retrieved business rules P, and the
rewritten SQL error ê — instead of the question alone, adds foreign-key structure, and
re-retrieves after a failed SQL attempt. Everything runs locally on CPU.

The full specification is in `docs/spec.md`. Read the relevant section before starting
any task, and follow its class names, data models and config keys.

## Who does what
- Shalin owns design decisions, experiments and results. Do not change the method,
  metrics, prompts or experiment design without asking first.
- Work in small steps: one class or one script per task, with tests.
- Explain non-obvious code in short comments; Shalin must be able to explain every file.

## Stack
- Python 3.11, virtualenv in `.venv`
- Retrieval: bm25s, sentence-transformers (BAAI/bge-small-en-v1.5 default), faiss-cpu
- Optional reranker: BAAI/bge-reranker-base (off by default)
- SQL: sqlglot (parsing), SQLite (execution, read-only)
- Graph: networkx
- Agent: langgraph, langchain-ollama; LLM = Ollama `qwen2.5-coder:3b`, temperature 0
- Config: pydantic + YAML; CLI: typer; demo: streamlit
- Tests: pytest; lint: ruff

## Repository layout
```
configs/            YAML configs (default, bird, erp, ablations/)
data/               downloads + generated data (git-ignored)
indexes/            built indexes per config hash (git-ignored)
eval/               erp_questions.jsonl, samples/, splits/
results/            runs/*.jsonl, summary.csv, figures/
src/schemascout/
  catalog/          BirdLoader, ErpLoader, ERPGenerator, SchemaCatalog,
                    GoldTableExtractor, TableDocBuilder
  retrieval/        BaseTableRetriever, BM25TableRetriever, DenseTableRetriever,
                    ConcatEvidenceRetriever, StateAwareRetriever, CrossEncoderReranker,
                    FKGraph, FKScorer, JoinPathExpander
  rules/            RuleChunker, RuleRetriever, EvidenceProvider
  agent/            LLMClient, SQLGenerator, SQLExecutor, ErrorClassifier,
                    ErrorRewriter, AgentGraph
  eval/             RetrievalMetrics, ExecutionMetrics, RecoveryMetrics, Stats,
                    Tuner, Reporter
  app/              StreamlitApp, CLI
  utils/            Config, Tracer, caching
scripts/            build_erp_db.py, build_index.py, run_retrieval.py, run_e2e.py,
                    make_report.py, ask.py
tests/
docs/               spec.md, architecture.md, results.md
```

## Coding rules
- Type hints on all functions; docstrings on public classes and methods.
- Pydantic models for all data passed between components (see spec section 7).
- All retrievers implement `BaseTableRetriever.rank(state, k) -> list[ScoredTable]`.
- Table ids are `db_id.table_name` everywhere.
- No hard-coded paths or hyperparameters: read them from the YAML config.
- Deterministic: fixed seed from config, LLM temperature 0, cache all LLM calls on disk.
- SQLite must be opened read-only (`file:...?mode=ro` with `uri=True`), with a timeout.
- Never commit data, indexes, model files or results/runs; scripts download or build them.
- Write a test for every new class in `tests/`, using small fixtures (no big downloads).

## Evaluation rules (do not break)
- Tune β, γ, λ only on the tune split (or BIRD train), never on the test split.
- All methods use the same table documents, k, encoder and generator.
- Never invent or edit result numbers. Results come only from scripts writing to `results/`.
- Every run saves its config, config hash and git commit next to its results.

## Commands
- Setup: `make setup`
- Build indexes: `make index CONFIG=configs/bird.yaml`
- Retrieval eval: `make eval CONFIG=configs/bird.yaml`
- End-to-end eval: `python scripts/run_e2e.py --config configs/erp.yaml`
- Demo: `make demo`
- Before finishing any task: run `ruff check .` and `pytest -q`; both must pass.

## When unsure
Ask instead of guessing, especially about method details, metrics or anything that would
change reported results.
