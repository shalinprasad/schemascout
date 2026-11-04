"""SQL generation (fixed prompt), read-only execution and error handling."""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import sqlglot
from sqlglot import exp

from schemascout.agent.llm import LLMClient
from schemascout.catalog.schema_catalog import SchemaCatalog, connect_ro
from schemascout.models import ErrorType, ExecResult
from schemascout.utils.text import split_identifier

# docs/spec.md section 7.4 — keep fixed across methods.
SQL_PROMPT = """You write SQLite queries. Use only the tables and columns below.

Schema:
{ddl_of_k_tables}

Business rules / evidence:
{evidence}

Question: {question}
{previous_attempt_block}
Return only the SQL in a ```sql block."""

PREVIOUS_ATTEMPT = """
Previous attempt:
```sql
{sql}
```
It failed with: {error}
"""

_SQL_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


class SQLGenerator:
    """Fill the fixed prompt with DDL of the tables sent, evidence and question."""

    def __init__(self, llm: LLMClient, catalog: SchemaCatalog) -> None:
        self.llm = llm
        self.catalog = catalog

    def build_prompt(
        self,
        question: str,
        evidence: str,
        tables: list[str],
        previous: tuple[str, str] | None = None,
    ) -> str:
        ddl = "\n\n".join(self.catalog.ddl(t) for t in tables)
        block = PREVIOUS_ATTEMPT.format(sql=previous[0], error=previous[1]) if previous else ""
        return SQL_PROMPT.format(
            ddl_of_k_tables=ddl,
            evidence=evidence or "(none)",
            question=question,
            previous_attempt_block=block,
        )

    def generate(
        self,
        question: str,
        evidence: str,
        tables: list[str],
        previous: tuple[str, str] | None = None,
    ) -> tuple[str, str]:
        """Return (sql, prompt)."""
        prompt = self.build_prompt(question, evidence, tables, previous)
        return extract_sql(self.llm.complete(prompt)), prompt


def extract_sql(text: str) -> str:
    """SQL from the first ```sql block; falls back to the text from SELECT/WITH."""
    m = _SQL_BLOCK.search(text)
    sql = m.group(1) if m else text
    if not m:
        start = re.search(r"\b(SELECT|WITH)\b", sql, re.I)
        sql = sql[start.start() :] if start else sql
    return sql.strip().rstrip(";").strip()


class SQLExecutor:
    """Run one statement on a SQLite DB opened read-only, with timeout and row cap."""

    def __init__(self, timeout_s: float, max_rows: int) -> None:
        self.timeout_s = timeout_s
        self.max_rows = max_rows

    def execute(self, sql: str, db: str | Path) -> ExecResult:
        t0 = time.perf_counter()
        conn = connect_ro(db, timeout=self.timeout_s)
        deadline = t0 + self.timeout_s
        # Abort long queries: SQLite calls this every 10k VM steps; non-zero = interrupt.
        conn.set_progress_handler(lambda: int(time.perf_counter() > deadline), 10_000)
        try:
            cur = conn.execute(sql)
            rows = cur.fetchmany(self.max_rows)
            cols = [d[0] for d in cur.description or []]
            result = ExecResult(sql=sql, columns=cols, rows=[list(r) for r in rows])
            if not rows:
                result.error_type = "empty"
            return _timed(result, t0)
        except sqlite3.Error as err:
            msg = str(err)
            etype = "timeout" if msg == "interrupted" else ErrorClassifier.from_message(msg)
            return _timed(ExecResult(sql=sql, error_type=etype, error_msg=msg), t0)
        except Exception as err:  # noqa: BLE001 - e.g. multiple statements, bad params
            return _timed(ExecResult(sql=sql, error_type="other", error_msg=str(err)), t0)
        finally:
            conn.close()


def _timed(r: ExecResult, t0: float) -> ExecResult:
    r.ms = (time.perf_counter() - t0) * 1000
    return r


class ErrorClassifier:
    """ok / no_such_column / no_such_table / empty / syntax / timeout / other."""

    @staticmethod
    def from_message(msg: str) -> ErrorType:
        m = msg.lower()
        if "no such column" in m or "ambiguous column" in m:
            return "no_such_column"
        if "no such table" in m:
            return "no_such_table"
        if "syntax error" in m or "incomplete input" in m or "unrecognized token" in m:
            return "syntax"
        if m == "interrupted":
            return "timeout"
        return "other"

    def classify(self, result: ExecResult) -> ErrorType:
        return result.error_type


class ErrorRewriter:
    """Turn a failed attempt into a retrieval query ê (rules in spec 7.4, no LLM).

    Returns "" when re-retrieval should be skipped (syntax error, timeout, other).
    """

    def rewrite(self, sql: str, result: ExecResult) -> str:
        etype = result.error_type
        if etype == "no_such_column":
            name = _error_target(result.error_msg)
            col = name.split(".")[-1]
            return _join(split_identifier(col), _clause_words(sql, col))
        if etype == "no_such_table":
            name = _error_target(result.error_msg)
            table = name.split(".")[-1]
            return _join(split_identifier(table), _columns_through(sql, table))
        if etype == "empty":
            return _where_words(sql)
        return ""


def _error_target(msg: str) -> str:
    return msg.split(":", 1)[1].strip() if ":" in msg else msg


def _join(*parts: str) -> str:
    words: list[str] = []
    for p in parts:
        for w in p.split():
            if w not in words:
                words.append(w)
    return " ".join(words)


def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return None


_CLAUSES = ("where", "joins", "group", "having", "order", "expressions")


def _clause_words(sql: str, col: str) -> str:
    """Identifier words and literals of the clause where column `col` appears."""
    tree = _parse(sql)
    if tree is None:
        return ""
    for c in tree.find_all(exp.Column):
        if c.name.lower() != col.lower():
            continue
        node = c
        while node.parent is not None and node.parent is not tree:
            node = node.parent
        return _words(node)
    return ""


def _columns_through(sql: str, table: str) -> str:
    """Columns referenced via the missing table or its alias."""
    tree = _parse(sql)
    if tree is None:
        return ""
    names = {table.lower()}
    for t in tree.find_all(exp.Table):
        if t.name.lower() == table.lower() and t.alias:
            names.add(t.alias.lower())
    cols = [c.name for c in tree.find_all(exp.Column) if c.table and c.table.lower() in names]
    return " ".join(split_identifier(c) for c in dict.fromkeys(cols))


def _where_words(sql: str) -> str:
    """Columns and literal values of the WHERE clause (empty result)."""
    tree = _parse(sql)
    if tree is None:
        return ""
    where = tree.find(exp.Where)
    return _words(where) if where is not None else ""


def _words(node: exp.Expression) -> str:
    parts = [split_identifier(c.name) for c in node.find_all(exp.Column)]
    parts += [str(lit.this) for lit in node.find_all(exp.Literal) if lit.is_string]
    return _join(*parts)
