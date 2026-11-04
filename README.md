# SchemaScout

Agentic text-to-SQL for large enterprise schemas (300+ tables). Tables are ranked from the
agent's state — question, retrieved business rules and rewritten SQL errors — not the question
alone, then expanded along foreign keys. Runs fully locally on CPU.

> Work in progress. See `docs/spec.md` for the design.

## Quickstart

Requires Python 3.11 and [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5-coder:3b
make setup
make test        # fast offline smoke tests
make test-slow   # embedding model + Ollama smoke tests
```
