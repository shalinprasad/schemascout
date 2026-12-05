"""Streamlit demo (docs/spec.md section 10). Run with `make demo`.

Live mode runs the agent (Ollama must be running); replay mode shows saved traces
from results/runs/, so a demo never depends on the LLM.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from schemascout.app.cli import method_config
from schemascout.eval import ExecutionMetrics
from schemascout.models import Example, Trajectory
from schemascout.utils.config import Config

ROOT = Path(__file__).resolve().parents[3]
# erp-034 shows error re-retrieval adding a missing table; erp-046 is a hard case
# (both methods miss the customer tables). Chosen from the saved e2e traces.
PRESETS = ["erp-034", "erp-037", "erp-040", "erp-028", "erp-046"]
METHOD_LABELS = {"SchemaScout": "state_aware", "Dense": "dense", "BM25": "bm25"}
REPLAY_RUNS = {"state_aware": "full__re_retrieve", "dense": "dense__frozen"}


@st.cache_resource(show_spinner="Loading indexes and models...")
def get_agent(db: str, method: str, k: int):  # noqa: ANN201 - AgentGraph
    from schemascout.workspace import make_agent

    return make_agent(method_config(db, method, k=k), method)


@st.cache_data
def eval_questions(db: str) -> dict[str, Example]:
    from schemascout.workspace import load_examples

    cfg = method_config(db, "dense")
    split = None if db == "erp" else "e2e_sample"
    try:
        return {e.qid: e for e in load_examples(cfg, split)}
    except (FileNotFoundError, ValueError):  # dev e2e sample not drawn yet
        return {e.qid: e for e in load_examples(cfg, None)}


@st.cache_data
def replay(db: str, run: str) -> dict[str, dict]:
    ds = "erp" if db == "erp" else "bird_dev_pooled"
    path = ROOT / "results" / "runs" / f"e2e__{ds}__{run}.jsonl"
    if not path.exists():
        return {}
    return {r["qid"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


@st.cache_data
def gold_result(db: str, qid: str) -> tuple[list, bool]:
    from schemascout.agent import SQLExecutor
    from schemascout.workspace import load_catalog

    ex = eval_questions(db)[qid]
    cat = load_catalog(method_config(db, "dense"))
    r = SQLExecutor(60, 10**6).execute(ex.gold_sql, cat.db_paths[ex.db_id])
    return r.rows, ExecutionMetrics.has_order_by(ex.gold_sql)


def results_tab() -> None:
    md = ROOT / "docs" / "results.md"
    if not md.exists():
        st.info("No results yet. Run `make eval` and `python scripts/make_report.py`.")
        return
    text = md.read_text()
    st.markdown(text.split("![")[0])
    for fig in sorted((ROOT / "results" / "figures").glob("*.png")):
        st.image(str(fig), caption=fig.stem)


def show_trajectory(t: Trajectory, evidence_ids: list[str], evidence: str, gold: list[str]) -> None:
    with st.expander("Evidence found", expanded=True):
        if evidence_ids:
            st.write(", ".join(f"`{i}`" for i in evidence_ids))
        st.text(evidence or "(none)")
    prev: set[str] = set()
    for a in t.attempts:
        st.subheader(f"Attempt {a.step + 1}")
        if a.state.error_query:
            st.markdown(f"**Rewritten error query ê:** `{a.state.error_query}`")
        rows = []
        sent = set(a.tables_sent)
        for s in a.ranking[:10]:
            rows.append(
                {
                    "rank": str(s.rank),
                    "table": s.table_id,
                    "sent": s.table_id in sent,
                    "gold": s.table_id in gold,
                    "score": round(s.score, 3),
                    "question": round(s.parts.q, 3),
                    "evidence": round(s.parts.p, 3),
                    "error": round(s.parts.e, 3),
                    "FK bonus": round(s.fk_bonus, 3),
                }
            )
        for tid in a.tables_sent:
            if tid not in {r["table"] for r in rows}:
                rows.append({"rank": "join path", "table": tid, "sent": True, "gold": tid in gold})
        st.markdown("**Tables chosen**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        new = sent - prev if prev else set()
        if new:
            st.success("Newly added tables: " + ", ".join(sorted(new)))
        prev = sent
        st.code(a.sql, language="sql")
        if a.result.error_type == "ok":
            st.caption(f"ok, {len(a.result.rows)} rows")
        else:
            st.error(f"{a.result.error_type}: {a.result.error_msg or 'no rows'}")


def main() -> None:
    st.set_page_config(page_title="SchemaScout", layout="wide")
    st.title("SchemaScout")
    st.caption("State-aware table retrieval for text-to-SQL on large enterprise schemas")
    with st.sidebar:
        db = st.radio("Database", ["erp", "bird"], format_func=str.upper)
        label = st.selectbox("Method", list(METHOD_LABELS))
        method = METHOD_LABELS[label]
        k = st.slider("k (tables sent)", 3, 10, Config.load().k)
        live = st.toggle("Live (needs Ollama)", value=False)
        if db == "erp":
            from schemascout.workspace import load_catalog

            st.metric("ERP tables", len(load_catalog(method_config("erp", "dense"))))
    ask_tab, res_tab = st.tabs(["Ask", "Results"])
    with res_tab:
        results_tab()
    with ask_tab:
        questions = eval_questions(db)
        presets = [q for q in PRESETS if q in questions] if db == "erp" else list(questions)[:5]
        choice = st.selectbox(
            "Example question",
            ["(type your own)"] + presets,
            format_func=lambda q: q if q not in questions else questions[q].question,
        )
        default = questions[choice].question if choice in questions else ""
        # One widget per preset, so choosing a preset fills the box with its question.
        question = st.text_input("Question", value=default, key=f"question_{choice}")
        ex = questions.get(choice) if choice in questions else None
        db_id = (
            ex.db_id
            if ex
            else ("erp" if db == "erp" else st.text_input("BIRD db_id", "california_schools"))
        )
        if not st.button("Ask", type="primary") or not question:
            return
        gold = ex.gold_tables if ex and ex.question == question else []
        if live:
            agent = get_agent(db, method, k)
            e = (
                ex
                if gold
                else Example(
                    qid="demo",
                    source="erp" if db == "erp" else "bird",
                    db_id=db_id,
                    question=question,
                    gold_sql="",
                )
            )
            with st.spinner("Retrieving tables and writing SQL..."):
                t = agent.run(e, "re_retrieve" if method == "state_aware" else "frozen")
            ev_ids, evidence = agent.evidence_ids(e), agent.evidence.get(e)
        else:
            run = REPLAY_RUNS.get(method)
            rec = replay(db, run).get(ex.qid) if (run and ex) else None
            if rec is None:
                st.warning("No saved trace for this question and method. Turn on live mode.")
                return
            t = Trajectory.model_validate(rec)
            ev_ids = rec.get("evidence_ids", [])
            evidence = t.attempts[0].state.evidence if t.attempts else ""
        show_trajectory(t, ev_ids, evidence, gold)
        st.subheader("Answer")
        last = t.attempts[-1].result if t.attempts else None
        if last and last.rows:
            st.dataframe(pd.DataFrame(last.rows, columns=last.columns or None).head(200))
        if gold and last:
            g_rows, ordered = gold_result(db, ex.qid)
            ok = ExecutionMetrics.match(last.rows, g_rows, ordered)
            (st.success if ok else st.error)(
                f"EX check against gold: {'match' if ok else 'no match'}"
            )
        st.caption(f"{t.n_calls} generator call(s), {t.total_ms / 1000:.1f}s")


main()
