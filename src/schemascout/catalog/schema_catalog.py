"""Pooled catalog of all tables: columns, types, keys, FKs, descriptions, samples."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from schemascout.models import Column, ForeignKey, Table

REPO_ROOT = Path(__file__).resolve().parents[3]


def _portable(path: Path) -> str:
    """Path relative to the repo root when it lies inside it, else absolute."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def table_id(db_id: str, name: str) -> str:
    """Canonical table id: lowercase `db_id.table_name`."""
    return f"{db_id.lower()}.{name.lower()}"


def connect_ro(path: str | Path, timeout: float = 10) -> sqlite3.Connection:
    """Open a SQLite file read-only (never writes, even by accident)."""
    return sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=timeout)


class SchemaCatalog:
    """All tables of one or more databases in one pooled index.

    Build with `from_sqlite` (one call per database), or the `from_bird` / `from_erp`
    helpers. Lookup is by table id (`db.table`, lowercase).
    """

    def __init__(self) -> None:
        self._tables: dict[str, Table] = {}
        self.db_paths: dict[str, Path] = {}

    # ---- building -------------------------------------------------------------------

    def add_sqlite(
        self,
        db_id: str,
        path: str | Path,
        descriptions: dict[str, dict] | None = None,
        extra_fks: Iterable[tuple[str, str, str, str]] = (),
        n_samples: int = 3,
    ) -> None:
        """Add every table of a SQLite DB.

        `descriptions` maps lowercase table name to
        `{"description": str, "columns": {lowercase col: desc}}`.
        `extra_fks` are `(table, column, ref_table, ref_column)` tuples (names, any case)
        for FKs that the SQLite file does not declare.
        """
        descriptions = descriptions or {}
        self.db_paths[db_id.lower()] = Path(path)
        conn = connect_ro(path)
        try:
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            lower_to_name = {n.lower(): n for n in names}
            for name in names:
                tid = table_id(db_id, name)
                desc = descriptions.get(name.lower(), {})
                col_desc = desc.get("columns", {})
                info = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
                columns = [
                    Column(
                        name=c[1],
                        type=c[2] or "",
                        desc=col_desc.get(c[1].lower(), ""),
                        samples=_samples(conn, name, c[1], n_samples),
                    )
                    for c in info
                ]
                pk = [c[1] for c in sorted(info, key=lambda c: c[5]) if c[5] > 0]
                fks = []
                for row in conn.execute(f'PRAGMA foreign_key_list("{name}")'):
                    ref = lower_to_name.get(str(row[2]).lower())
                    if ref is None:
                        continue  # FK to a table that does not exist
                    ref_col = row[4] or (pk[0] if pk else "")
                    fks.append(
                        ForeignKey(
                            column=row[3], ref_table=table_id(db_id, ref), ref_column=ref_col
                        )
                    )
                self._tables[tid] = Table(
                    id=tid,
                    db_id=db_id.lower(),
                    name=name,
                    columns=columns,
                    pk=pk,
                    fks=fks,
                    description=desc.get("description", ""),
                )
            for t, c, rt, rc in extra_fks:
                src = self._tables.get(table_id(db_id, t))
                dst_name = lower_to_name.get(rt.lower())
                if src is None or dst_name is None:
                    continue
                fk = ForeignKey(column=c, ref_table=table_id(db_id, dst_name), ref_column=rc)
                if fk not in src.fks:
                    src.fks.append(fk)
        finally:
            conn.close()

    @classmethod
    def from_bird(
        cls, bird_dir: str | Path, n_samples: int = 3, split: str = "dev"
    ) -> SchemaCatalog:
        """Pooled catalog over all BIRD databases of a split (dev: 75 tables).

        For `split="train"`, `bird_dir` is the BIRD train folder
        (`train_tables.json`, `train_databases/`).
        """
        bird_dir = Path(bird_dir)
        cat = cls()
        tables_json = json.loads((bird_dir / f"{split}_tables.json").read_text())
        for db in tables_json:
            db_id = db["db_id"]
            db_dir = bird_dir / f"{split}_databases" / db_id
            cat.add_sqlite(
                db_id,
                db_dir / f"{db_id}.sqlite",
                descriptions=load_bird_descriptions(db_dir / "database_description"),
                extra_fks=_bird_fks(db),
                n_samples=n_samples,
            )
        return cat

    @classmethod
    def merged(cls, *catalogs: SchemaCatalog) -> SchemaCatalog:
        """One pooled catalog from several (bird_pooled = BIRD dev + BIRD train).

        Databases must not repeat across the inputs. FKs stay inside their own
        database, so the FK graph has no cross-database edges (checked here).
        """
        cat = cls()
        for c in catalogs:
            clash = set(c.db_paths) & set(cat.db_paths)
            if clash:
                raise ValueError(f"database in more than one catalog: {sorted(clash)}")
            cat._tables.update(c._tables)
            cat.db_paths.update(c.db_paths)
        cross = [(a, b) for a, b in cat.fk_edges() if a.split(".")[0] != b.split(".")[0]]
        if cross:
            raise ValueError(f"cross-database FK edges: {cross[:3]}")
        return cat

    @classmethod
    def from_spider_union(
        cls, spider_dir: str | Path, union_list: str | Path, n_samples: int = 3
    ) -> SchemaCatalog:
        """SpiderUnion (CRUSH4SQL): every Spider database named in `union_list` pooled.

        `union_list` has one `db.table.column` per line (CRUSH4SQL's spider_UNION.txt:
        166 databases, 876 tables, 4,502 columns). FKs come from the SQLite files plus
        Spider's `tables.json`.
        """
        spider_dir = Path(spider_dir)
        # One entry per line, not per word: some column names contain spaces
        # ("perpetrator.people.home town"), and splitting on whitespace would turn
        # "town" into a database name.
        lines = Path(union_list).read_text().splitlines()
        dbs = sorted({line.split(".", 1)[0] for line in lines if line.strip()})
        meta = {d["db_id"]: d for d in json.loads((spider_dir / "tables.json").read_text())}
        cat = cls()
        for db_id in dbs:
            cat.add_sqlite(
                db_id,
                spider_dir / "database" / db_id / f"{db_id}.sqlite",
                extra_fks=_bird_fks(meta[db_id]) if db_id in meta else (),
                n_samples=n_samples,
            )
        return cat

    @classmethod
    def from_erp(
        cls, db_path: str | Path, dictionary_path: str | Path, n_samples: int = 3
    ) -> SchemaCatalog:
        """Catalog of the synthetic ERP database plus its data dictionary."""
        cat = cls()
        dictionary = json.loads(Path(dictionary_path).read_text())
        descriptions = {
            name.lower(): {
                "description": entry.get("description", ""),
                "columns": {k.lower(): v for k, v in entry.get("columns", {}).items()},
            }
            for name, entry in dictionary.items()
        }
        cat.add_sqlite("erp", db_path, descriptions=descriptions, n_samples=n_samples)
        return cat

    # ---- persistence ----------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write the catalog as JSON (so scripts skip re-reading big SQLite files)."""
        # Paths inside the repo are stored relative to it, so a cached catalog keeps
        # working when the project is copied to another machine (e.g. Colab).
        data = {
            "db_paths": {k: _portable(v) for k, v in self.db_paths.items()},
            "tables": [t.model_dump() for t in self.tables()],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: str | Path) -> SchemaCatalog:
        data = json.loads(Path(path).read_text())
        cat = cls()
        cat.db_paths = {
            k: Path(v) if Path(v).is_absolute() else REPO_ROOT / v
            for k, v in data["db_paths"].items()
        }
        for t in data["tables"]:
            table = Table.model_validate(t)
            cat._tables[table.id] = table
        return cat

    # ---- lookup ---------------------------------------------------------------------

    def tables(self, db_id: str | None = None) -> list[Table]:
        """All tables (optionally of one database), sorted by id."""
        out = sorted(self._tables.values(), key=lambda t: t.id)
        return [t for t in out if db_id is None or t.db_id == db_id.lower()]

    def ids(self) -> list[str]:
        return sorted(self._tables)

    def get(self, tid: str) -> Table:
        return self._tables[tid.lower()]

    def __contains__(self, tid: str) -> bool:
        return tid.lower() in self._tables

    def __len__(self) -> int:
        return len(self._tables)

    def db_of(self, tid: str) -> str:
        return self.get(tid).db_id

    def fk_edges(self) -> list[tuple[str, str]]:
        """Undirected FK edges as sorted (table_id, table_id) pairs, no self loops."""
        edges = set()
        for t in self._tables.values():
            for fk in t.fks:
                if fk.ref_table != t.id:
                    edges.add(tuple(sorted((t.id, fk.ref_table))))
        return sorted(edges)

    def ddl(self, tid: str) -> str:
        """CREATE TABLE text for the prompt (original names, quoted when needed)."""
        t = self.get(tid)
        # (code, comment) pairs so the separating comma lands before the `--` comment.
        items: list[tuple[str, str]] = [
            (f"  {_q(c.name)} {c.type}".rstrip(), _short(c.desc) if c.desc else "")
            for c in t.columns
        ]
        if t.pk:
            items.append((f"  PRIMARY KEY ({', '.join(_q(p) for p in t.pk)})", ""))
        for fk in t.fks:
            ref = self.get(fk.ref_table).name
            items.append(
                (f"  FOREIGN KEY ({_q(fk.column)}) REFERENCES {_q(ref)}({_q(fk.ref_column)})", "")
            )
        lines = []
        for i, (code, comment) in enumerate(items):
            sep = "," if i < len(items) - 1 else ""
            lines.append(f"{code}{sep}  -- {comment}" if comment else f"{code}{sep}")
        body = "\n".join(lines)
        head = f"-- {_short(t.description, 200)}\n" if t.description else ""
        return f"{head}CREATE TABLE {_q(t.name)} (\n{body}\n);"


def load_bird_descriptions(desc_dir: Path) -> dict[str, dict]:
    """Read BIRD `database_description/*.csv` into {table: {"columns": {col: desc}}}."""
    out: dict[str, dict] = {}
    if not desc_dir.exists():
        return out
    for path in sorted(desc_dir.glob("*.csv")):
        cols: dict[str, str] = {}
        for row in _read_csv(path):
            name = (row.get("original_column_name") or "").strip()
            if not name:
                continue
            parts = [row.get("column_name", ""), row.get("column_description", "")]
            value_desc = (row.get("value_description") or "").strip()
            if value_desc:
                parts.append(value_desc)
            # Drop repeats like "CDSCode, CDSCode" and the raw column name itself.
            seen: list[str] = []
            for p in (p.strip() for p in parts):
                if p and p.lower() != name.lower() and p not in seen:
                    seen.append(p)
            cols[name.lower()] = "; ".join(seen)
        out[path.stem.lower()] = {"description": "", "columns": cols}
    return out


def _read_csv(path: Path) -> list[dict]:
    for enc in ("utf-8-sig", "latin-1"):  # a few BIRD CSVs are not UTF-8
        try:
            with path.open(encoding=enc, newline="") as fh:
                return [
                    {(k or "").strip(): (v or "") for k, v in r.items()} for r in csv.DictReader(fh)
                ]
        except UnicodeDecodeError:
            continue
    return []


def _bird_fks(db: dict) -> list[tuple[str, str, str, str]]:
    """FKs listed in a BIRD/Spider tables.json entry (column indexes) as name tuples."""
    tables = db["table_names_original"]
    cols = db["column_names_original"]
    out = []
    for a, b in db["foreign_keys"]:
        ta, ca = cols[a]
        tb, cb = cols[b]
        out.append((tables[ta], ca, tables[tb], cb))
    return out


def _samples(conn: sqlite3.Connection, table: str, col: str, n: int) -> list[str]:
    """Up to n distinct, non-null, short sample values (deterministic order)."""
    if n <= 0:
        return []
    try:
        rows = conn.execute(
            f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT {n * 4}'
        ).fetchall()
    except sqlite3.Error:
        return []
    vals = [str(r[0]) for r in rows if len(str(r[0])) <= 40]
    return vals[:n]


def _q(name: str) -> str:
    """Quote identifiers that are not plain words (BIRD has spaces and parentheses)."""
    return name if name.replace("_", "").isalnum() and not name[0].isdigit() else f"`{name}`"


def _short(text: str, n: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."
