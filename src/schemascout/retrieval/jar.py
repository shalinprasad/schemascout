"""B6: JAR, join-aware multi-table retrieval (Chen, Zhang and Roth, ACL 2024).

Ported from the published code (github.com/peterbaile/jar: ilp.py, compatibility.py)
and solved with the same free solver library (python-mip, CBC). REaR has no public
code, so B6 is JAR (the proposal names "REaR or JAR").

Kept from the published code:
- the mixed-integer program: variables, constraints (equations 2-15 in ilp.py) and
  the four-part objective with weights w1..w5 (fine-grained sub-query/column
  relevance, sub-query coverage, table-table compatibility, coarse question/table
  relevance, coverage cap); k tables chosen out of the top t candidates, k-1 joins;
- the published query decompositions (data/<dataset>/decomp.json, made with
  gpt-3.5 by the JAR authors), used as provided;
- the column compatibility score: (0.5 * value overlap + 0.5 * (0.5 * semantic +
  0.5 * exact name overlap)) * max uniqueness, only for columns of the same type.
  The value overlap keeps the published formula |A & B| / |B| (B = the second
  column's distinct values).

What differs (same rules as every other method here):
- coarse and fine-grained relevance use our BGE encoder, not Contriever;
- compatibility is computed only between tables of the same database (a join across
  databases cannot execute), on the fly for the candidates, keeping the
  `max_col_pairs` best column pairs per table pair so the program stays solvable;
- column types are mapped from SQLite declared types to text / number / time;
- questions without a published decomposition (e.g. BIRD single-table questions,
  which JAR skips) use the question itself as the only sub-query;
- if the program finds no solution in time, or k >= t, the coarse top-k is returned.
"""

from __future__ import annotations

import json
import os
import select
import signal
import sys
import time
from functools import lru_cache

import numpy as np

from schemascout.catalog.schema_catalog import SchemaCatalog, connect_ro
from schemascout.models import ScoredTable, State
from schemascout.utils.config import Config, JarCfg


def load_decompositions(cfg: Config) -> dict[str, list[str]]:
    """Published JAR decompositions keyed by question text (stripped, lowercase).

    Files: `<jar_dir>/<bird|spider>/decomp.json` (one list of sub-queries per row of
    the same folder's `dev.json`). Missing files give an empty dict.
    """
    sub = {"bird_dev_pooled": "bird", "spider_union": "spider"}.get(cfg.dataset)
    if sub is None:
        return {}
    folder = cfg.resolve(cfg.paths.jar_dir) / sub
    if not (folder / "decomp.json").exists():
        return {}
    decomp = json.loads((folder / "decomp.json").read_text())
    rows = json.loads((folder / "dev.json").read_text())
    return {_key(r["question"]): [str(x) for x in d] for r, d in zip(rows, decomp, strict=False)}


def _solve_isolated(
    m,  # noqa: ANN001 - a mip.Model
    xs: list,
    max_seconds: float,
    hang_s: float | None = None,
    tries: int = 3,
) -> tuple[str, list | None]:
    """Solve `m` in a forked child and return (status name, values of `xs`).

    CBC sometimes crashes (SIGSEGV) inside its C library, which kills the whole process.
    In a child process a crash only ends the child: the parent gets ("CRASHED", None)
    and JAR uses its fallback for that one solve. Same model, seed and time limit, so a
    solve that does not crash gives the same result as solving in-process.

    A forked child can also hang before solving (a lock held by another thread of the
    parent at fork time). A child silent for `hang_s` seconds is killed and the solve
    is tried again; after `tries` hangs it is solved in-process. Either way the answer
    is the real solve's, so hangs do not change results.
    """
    hang_s = hang_s if hang_s is not None else 2 * max_seconds + 60
    for _ in range(tries):
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # child: solve, send status and values, exit without cleanup
            try:
                os.close(r)
                st = m.optimize(max_seconds=max_seconds)
                with os.fdopen(w, "w") as fh:
                    fh.write(json.dumps([st.name, [v.x for v in xs]]))
            finally:
                os._exit(0)
        os.close(w)
        chunks, deadline, hung = [], time.monotonic() + hang_s, False
        with os.fdopen(r, "rb") as fh:
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([fh], [], [], left)[0]:
                    hung = True
                    break
                chunk = os.read(fh.fileno(), 1 << 16)
                if not chunk:  # child closed the pipe: finished or crashed
                    break
                chunks.append(chunk)
        if hung:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            print("[jar] solver child hung; killed it and retrying", file=sys.stderr)
            continue
        os.waitpid(pid, 0)
        data = b"".join(chunks)
        if not data:
            print("[jar] CBC crashed on one solve; using the fallback ranking", file=sys.stderr)
            return "CRASHED", None
        name, vals = json.loads(data)
        return name, vals
    print("[jar] solver child hung every time; solving in-process", file=sys.stderr)
    st = m.optimize(max_seconds=max_seconds)
    return st.name, [v.x for v in xs]


def _key(question: str) -> str:
    return " ".join(question.lower().split())


def _words(text: str) -> str:
    """JAR's process_word_fast: underscores to spaces, drop dots, lowercase."""
    return text.replace("_", " ").replace(".", "").lower().strip()


def overlap_coefficient(a: str, b: str) -> float:
    """Exact name overlap from the JAR code: |A & B| / min(|A|, |B|) over words."""
    s1, s2 = set(_words(a).split(" ")), set(_words(b).split(" "))
    return len(s1 & s2) / min(len(s1), len(s2))


def type_class(sql_type: str) -> str:
    """SQLite declared type -> text / number / time (JAR compares Spider-style types)."""
    t = sql_type.lower()
    if any(x in t for x in ("date", "time", "year")):
        return "time"
    if any(x in t for x in ("int", "real", "num", "float", "double", "dec", "bool")):
        return "number"
    return "text"


class JarSelector:
    """Choose k connected, query-covering tables out of the coarse dense candidates."""

    def __init__(
        self,
        catalog: SchemaCatalog,
        encoder,  # noqa: ANN001 - Encoder or a test fake
        cfg: JarCfg,
        decompositions: dict[str, list[str]] | None = None,
    ) -> None:
        self.catalog = catalog
        self.encoder = encoder
        self.cfg = cfg
        self.decompositions = decompositions or {}
        self._col_vecs: dict[str, np.ndarray] = {}
        self._pairs: dict[tuple[str, str], list[tuple[int, int, float]]] = {}
        self.last_status = ""

    # ---- relevance --------------------------------------------------------------------
    def sub_queries(self, question: str) -> list[str]:
        subs = self.decompositions.get(_key(question)) or [question]
        return [s.replace(":", " ") for s in subs]

    def col_vecs(self, tid: str) -> np.ndarray:
        """Embeddings of 'db table column' per column (JAR's serialisation)."""
        if tid not in self._col_vecs:
            t = self.catalog.get(tid)
            texts = [_words(f"{t.db_id} {t.name} {c.name}") for c in t.columns]
            self._col_vecs[tid] = self.encoder.encode(texts)
        return self._col_vecs[tid]

    # ---- compatibility ----------------------------------------------------------------
    @lru_cache(maxsize=256)  # noqa: B019 - pair scores are cached; keep memory bounded
    def _column(self, tid: str, col: str) -> tuple[frozenset, float]:
        """(distinct values up to max_values, uniqueness = distinct / rows)."""
        t = self.catalog.get(tid)
        conn = connect_ro(self.catalog.db_paths[t.db_id])
        # Some Spider databases hold non-UTF-8 text; drop invalid bytes (as Spider's own
        # evaluation code does). Valid UTF-8 text is read exactly as before.
        conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")
        try:
            q = f'"{col}"'
            n_rows, n_dist, has_null = conn.execute(
                f'SELECT COUNT(*), COUNT(DISTINCT {q}), MAX({q} IS NULL) FROM "{t.name}"'
            ).fetchone()
            vals = conn.execute(
                f'SELECT DISTINCT {q} FROM "{t.name}" LIMIT {self.cfg.max_values}'
            ).fetchall()
        finally:
            conn.close()
        # The JAR code counts NULL as one more distinct value (Python set of rows).
        uniq = (n_dist + (1 if has_null else 0)) / n_rows if n_rows else 0.0
        return frozenset(v[0] for v in vals), uniq

    def pair_scores(self, t1: str, t2: str) -> list[tuple[int, int, float]]:
        """Best column pairs (col index in t1, col index in t2, compatibility) for two
        tables of the same database; symmetric (computed in sorted id order)."""
        a, b = sorted((t1, t2))
        if (a, b) not in self._pairs:
            self._pairs[(a, b)] = self._compute_pairs(a, b)
        pairs = self._pairs[(a, b)]
        return pairs if (a, b) == (t1, t2) else [(l_, k_, s) for k_, l_, s in pairs]

    def _compute_pairs(self, a: str, b: str) -> list[tuple[int, int, float]]:
        ta, tb = self.catalog.get(a), self.catalog.get(b)
        if ta.db_id != tb.db_id:
            return []
        sem = self.col_vecs(a) @ self.col_vecs(b).T
        out = []
        for k, ca in enumerate(ta.columns):
            for l_, cb in enumerate(tb.columns):
                if type_class(ca.type) != type_class(cb.type):
                    continue
                va, ua = self._column(a, ca.name)
                vb, ub = self._column(b, cb.name)
                u = max(ua, ub)
                if u == 0:
                    continue
                jac = len(va & vb) / len(vb) if vb else 0.0
                exact = overlap_coefficient(
                    f"{ta.db_id} {ta.name} {ca.name}", f"{tb.db_id} {tb.name} {cb.name}"
                )
                score = (0.5 * jac + 0.5 * (0.5 * float(sem[k, l_]) + 0.5 * exact)) * u
                if score > 0:
                    out.append((k, l_, score))
        out.sort(key=lambda x: (-x[2], x[0], x[1]))
        return out[: self.cfg.max_col_pairs]

    # ---- the program ------------------------------------------------------------------
    def select(self, state: State, candidates: list[ScoredTable], k: int) -> list[str] | None:
        """Table ids chosen by the program, or None (no solution / k >= candidates)."""
        import mip

        top = [c.table_id for c in candidates[: self.cfg.candidates]]
        if k >= len(top):
            self.last_status = "k>=t"
            return None
        w1, w2, w3, w4, w5 = self.cfg.weights
        subs = self.sub_queries(state.question)
        sub_vecs = np.stack([self.encoder.query(s) for s in subs])
        coarse = {c.table_id: c.score for c in candidates}
        n_t, n_q = len(top), len(subs)
        n_cols = [len(self.catalog.get(t).columns) for t in top]
        tr = [[sub_vecs[i] @ self.col_vecs(t).T for t in top] for i in range(n_q)]

        m = mip.Model(sense=mip.MAXIMIZE, solver_name=mip.CBC)
        m.verbose = 0
        m.seed = 0
        m.threads = 1
        big = 1_000_000
        b = [m.add_var(var_type=mip.BINARY) for _ in range(n_t)]
        e = [m.add_var(var_type=mip.BINARY) for _ in range(n_t)]
        fs = [m.add_var(lb=0) for _ in range(n_t)]
        ft = [m.add_var(lb=0, ub=1) for _ in range(n_t)]
        dr = [
            [[m.add_var(var_type=mip.BINARY) for _ in range(n_cols[j])] for j in range(n_t)]
            for _ in range(n_q)
        ]
        q = [m.add_var(var_type=mip.BINARY) for _ in range(n_q)]

        # Join variables only for compatible column pairs (both directions).
        c: dict[tuple[int, int, int, int], tuple] = {}  # (i,j,k,l) -> (cvar, fvar, cr)
        for i in range(n_t):
            for j in range(n_t):
                if i == j:
                    continue
                for k_, l_, cr in self.pair_scores(top[i], top[j]):
                    c[(i, j, k_, l_)] = (
                        m.add_var(var_type=mip.BINARY),
                        m.add_var(lb=0),
                        cr,
                    )

        m += mip.xsum(b) == k  # eq 2
        m += mip.xsum(v[0] for v in c.values()) <= k - 1
        for i in range(n_t):
            for j in range(n_t):
                if i != j:  # eq 4: at most one join column pair per ordered table pair
                    m += mip.xsum(v[0] for key, v in c.items() if key[:2] == (i, j)) <= 1
        for (i, j, k_, l_), (cv, fv, _) in c.items():
            rev = c.get((j, i, l_, k_))
            m += 2 * (cv + (rev[0] if rev else 0)) <= b[i] + b[j]  # eq 3
            m += (1 / k) * fv <= cv  # eq 15
            m += cv <= big * fv
        for i in range(n_q):
            for j in range(n_t):
                m += mip.xsum(dr[i][j]) <= 1  # eq 5
        for j in range(n_t):
            for k_ in range(n_cols[j]):
                m += (1 / n_q) * mip.xsum(dr[i][j][k_] for i in range(n_q)) <= b[j]  # eq 6
        for i in range(n_q):
            m += q[i] <= mip.xsum(dr[i][j][k_] for j in range(n_t) for k_ in range(n_cols[j]))
        m += (
            mip.xsum(
                dr[i][j][k_] for i in range(n_q) for j in range(n_t) for k_ in range(n_cols[j])
            )
            <= w5 * n_q
        )  # eq 10
        for i in range(n_t):  # eq 12: flow conservation (the chosen tables are connected)
            inflow = mip.xsum(v[1] for key, v in c.items() if key[1] == i)
            outflow = mip.xsum(v[1] for key, v in c.items() if key[0] == i)
            m += fs[i] + inflow == ft[i] + outflow
        m += mip.xsum(ft) == k  # eq 13
        m += mip.xsum(e) == 1  # eq 14
        for i in range(n_t):
            m += e[i] <= big * b[i]
            m += fs[i] == k * e[i]

        obj = w1 * mip.xsum(
            float(tr[i][j][k_]) * dr[i][j][k_]
            for i in range(n_q)
            for j in range(n_t)
            for k_ in range(n_cols[j])
        )
        obj += w2 * mip.xsum(q)
        obj += w4 * mip.xsum(float(coarse[top[i]]) * b[i] for i in range(n_t))
        obj += mip.xsum(
            w3 * 0.5 * (cr + (c[(j, i, l_, k_)][2] if (j, i, l_, k_) in c else 0.0)) * cv
            for (i, j, k_, l_), (cv, _, cr) in c.items()
        )
        m.objective = mip.maximize(obj)
        # On Linux (the Colab runs) the solve runs in a child process, so a CBC crash
        # gives the fallback instead of killing the run; elsewhere it runs in-process.
        if sys.platform.startswith("linux") or os.environ.get("SCHEMASCOUT_JAR_ISOLATE"):
            name, xs = _solve_isolated(m, list(b), self.cfg.time_limit_s)
        else:
            st = m.optimize(max_seconds=self.cfg.time_limit_s)
            name, xs = st.name, [v.x for v in b]
        self.last_status = name
        if name not in ("OPTIMAL", "FEASIBLE"):
            return None
        chosen = [top[i] for i in range(n_t) if xs[i] is not None and xs[i] > 0.5]
        return chosen if len(chosen) == k else None


def jar_ranking(
    selector: JarSelector, state: State, candidates: list[ScoredTable], k: int
) -> list[ScoredTable]:
    """Chosen tables first (in coarse order), then the other candidates; ranks 1..n.
    Falls back to the coarse order when the program has no answer."""
    chosen = selector.select(state, candidates, k)
    if chosen:
        head = [c for c in candidates if c.table_id in set(chosen)]
        out = head + [c for c in candidates if c.table_id not in set(chosen)]
    else:
        out = list(candidates)
    for i, s in enumerate(out, start=1):
        s.rank = i
    return out
