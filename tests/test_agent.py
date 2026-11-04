import pytest

from schemascout.agent import (
    AgentGraph,
    ErrorClassifier,
    ErrorRewriter,
    LLMClient,
    SQLExecutor,
    SQLGenerator,
    db_resolver,
    extract_sql,
)
from schemascout.models import Example, ExecResult
from schemascout.retrieval import RetrievalPipeline
from schemascout.rules import EvidenceProvider
from schemascout.utils.config import Config, LLMCfg


class ScriptedOllama:
    """Fake ollama client: returns the scripted replies in order, records prompts."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, model, prompt, options, keep_alive):  # noqa: ANN001, ANN201
        self.prompts.append(prompt)
        return {"response": self.replies.pop(0)}


def test_extract_sql() -> None:
    assert extract_sql("Here:\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Sure! SELECT a FROM t") == "SELECT a FROM t"


def test_executor_read_only_errors_and_rows(tiny_db) -> None:
    ex = SQLExecutor(timeout_s=5, max_rows=1)
    ok = ex.execute("SELECT cust_nm FROM cust_mst ORDER BY cust_id", tiny_db)
    assert ok.error_type == "ok" and ok.rows == [["Acme"]] and ok.columns == ["cust_nm"]
    assert ex.execute("SELECT * FROM cust_mst WHERE 0", tiny_db).error_type == "empty"
    assert ex.execute("SELECT nope FROM cust_mst", tiny_db).error_type == "no_such_column"
    assert ex.execute("SELECT * FROM nope", tiny_db).error_type == "no_such_table"
    assert ex.execute("SELEC 1", tiny_db).error_type == "syntax"
    w = ex.execute("INSERT INTO vend_mst VALUES (9, 'x')", tiny_db)
    assert w.error_type == "other" and "readonly" in w.error_msg


def test_executor_timeout(tiny_db) -> None:
    slow = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    r = SQLExecutor(timeout_s=0.2, max_rows=10).execute(slow, tiny_db)
    assert r.error_type == "timeout"


def test_error_classifier() -> None:
    c = ErrorClassifier()
    assert c.from_message("no such column: T1.x") == "no_such_column"
    assert c.from_message("ambiguous column name: id") == "no_such_column"
    assert c.from_message("no such table: foo") == "no_such_table"
    assert c.from_message('near "FROM": syntax error') == "syntax"
    assert c.from_message("interrupted") == "timeout"
    assert c.classify(ExecResult(sql="", error_type="empty")) == "empty"


def test_error_rewriter_rules() -> None:
    rw = ErrorRewriter()
    sql = "SELECT c.cust_nm FROM cust_mst c WHERE c.tier_desc = 'Gold'"
    e = rw.rewrite(
        sql,
        ExecResult(sql=sql, error_type="no_such_column", error_msg="no such column: c.tier_desc"),
    )
    assert e.startswith("tier desc") and "Gold" in e
    sql2 = "SELECT x.rep_id, x.pct_split FROM cust_rep_xref x"
    e2 = rw.rewrite(
        sql2,
        ExecResult(sql=sql2, error_type="no_such_table", error_msg="no such table: cust_rep_xref"),
    )
    assert e2 == "cust rep xref id pct split"  # words are de-duplicated
    sql3 = "SELECT * FROM so_hdr WHERE stat_cd = 'O' AND whse_cd = 'CHI'"
    e3 = rw.rewrite(sql3, ExecResult(sql=sql3, error_type="empty"))
    assert e3 == "stat cd whse O CHI"
    assert rw.rewrite("SELEC", ExecResult(sql="SELEC", error_type="syntax")) == ""


def test_llm_client_caches(tmp_path) -> None:
    fake = ScriptedOllama(["```sql\nSELECT 1\n```"])
    llm = LLMClient(LLMCfg(), tmp_path, seed=1, client=fake)
    assert llm.complete("p") == llm.complete("p")
    assert llm.calls == 1 and llm.hits == 1 and len(fake.prompts) == 1


def _agent(tiny_catalog, tiny_db, fake_encoder, tmp_path, replies, k=1):
    cfg = Config.load(
        None,
        **{
            "k": k,
            "m": 8,
            "paths.index_dir": str(tmp_path),
            "structure.join_path": False,
            "structure.fk_lambda": 0.0,
        },
    )
    pipe = RetrievalPipeline(cfg, tiny_catalog, fake_encoder)
    fake = ScriptedOllama(replies)
    llm = LLMClient(cfg.llm, tmp_path / "cache", seed=1, client=fake)
    agent = AgentGraph(
        pipe,
        EvidenceProvider(),
        SQLGenerator(llm, tiny_catalog),
        SQLExecutor(5, 100),
        db_resolver({"erp": tiny_db}),
        max_calls=3,
    )
    return agent, fake


EX = Example(qid="t1", source="erp", db_id="erp", question="customer names", gold_sql="")


def test_agent_stops_on_success(tiny_catalog, tiny_db, fake_encoder, tmp_path) -> None:
    agent, fake = _agent(
        tiny_catalog, tiny_db, fake_encoder, tmp_path, ["```sql\nSELECT cust_nm FROM cust_mst\n```"]
    )
    t = agent.run(EX, "re_retrieve")
    assert t.n_calls == 1 and t.attempts[0].result.error_type == "ok"
    assert "Return only the SQL in a ```sql block." in fake.prompts[0]


def test_agent_re_retrieves_after_missing_table(
    tiny_catalog, tiny_db, fake_encoder, tmp_path
) -> None:
    replies = ["```sql\nSELECT x.rep_id FROM cust_rep_xref x\n```", "```sql\nSELECT 1\n```"]
    agent, fake = _agent(tiny_catalog, tiny_db, fake_encoder, tmp_path, replies)
    agent.executor.execute = _fail_first(agent.executor.execute)
    t = agent.run(EX, "re_retrieve")
    assert t.n_calls == 2
    assert t.attempts[1].state.error_query.startswith("cust rep xref")
    assert "Previous attempt" not in fake.prompts[1]  # retriever-only signal in this mode


def test_agent_frozen_keeps_tables_and_shows_error(
    tiny_catalog, tiny_db, fake_encoder, tmp_path
) -> None:
    replies = ["```sql\nSELECT nope FROM cust_mst\n```"] * 3
    replies[1] = "```sql\nSELECT nope2 FROM cust_mst\n```"
    replies[2] = "```sql\nSELECT nope3 FROM cust_mst\n```"
    agent, fake = _agent(tiny_catalog, tiny_db, fake_encoder, tmp_path, replies)
    t = agent.run(EX, "frozen")
    assert t.n_calls == 3  # max_calls
    assert len({tuple(a.tables_sent) for a in t.attempts}) == 1
    assert "Previous attempt" in fake.prompts[1] and "no such column: nope" in fake.prompts[1]
    with pytest.raises(ValueError):
        agent.run(EX, "bogus")


def _fail_first(execute):
    """Wrap execute so the first call reports a missing table."""
    state = {"n": 0}

    def wrapped(sql, db):
        state["n"] += 1
        if state["n"] == 1:
            return ExecResult(
                sql=sql, error_type="no_such_table", error_msg="no such table: cust_rep_xref"
            )
        return execute(sql, db)

    return wrapped
