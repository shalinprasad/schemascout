import json
from pathlib import Path

from schemascout.catalog import (
    BirdLoader,
    ErpLoader,
    GoldTableExtractor,
    SchemaCatalog,
    TableDocBuilder,
)
from schemascout.catalog.erp_generator import ERPGenerator
from schemascout.catalog.schema_catalog import load_bird_descriptions
from schemascout.utils.config import TableDocOpts
from schemascout.utils.text import split_identifier

FIXTURES = Path(__file__).parent / "fixtures"


def test_split_identifier() -> None:
    assert split_identifier("AvgScrMath") == "avg scr math"
    assert split_identifier("cust_rep_xref") == "cust rep xref"
    assert split_identifier("FRPM Count (K-12)") == "frpm count k 12"
    assert split_identifier("NumGE1500") == "num ge 1500"


def test_gold_extractor_30_hand_checked_bird_questions() -> None:
    cases = json.loads((FIXTURES / "bird_gold_tables_30.json").read_text())
    assert len(cases) == 30
    ex = GoldTableExtractor()
    for c in cases:
        assert sorted(ex.extract(c["sql"])) == c["tables"], c["qid"]


def test_gold_extractor_aliases_ctes_and_ids() -> None:
    ex = GoldTableExtractor()
    sql = (
        "WITH x AS (SELECT * FROM so_hdr) "
        "SELECT * FROM x JOIN cust_mst AS c ON c.cust_id = x.cust_id"
    )
    assert ex.extract(sql) == {"so_hdr", "cust_mst"}
    assert ex.extract("SELECT 1 FROM `Player_Attributes` p", "European") == {
        "european.player_attributes"
    }


def test_catalog_tables_fks_and_ddl(tiny_catalog: SchemaCatalog, tmp_path: Path) -> None:
    assert len(tiny_catalog) == 8
    assert "erp.cust_mst" in tiny_catalog
    assert ("erp.cust_mst", "erp.so_hdr") in tiny_catalog.fk_edges()
    t = tiny_catalog.get("erp.cust_mst")
    assert t.pk == ["cust_id"] and t.description == "Customer master"
    assert t.columns[0].samples == ["1", "2"]
    ddl = tiny_catalog.ddl("erp.so_line")
    assert (
        "CREATE TABLE so_line" in ddl and "FOREIGN KEY (item_id) REFERENCES inv_mst(item_id)" in ddl
    )
    # every column line ends with a comma before any comment, except the last line
    tiny_catalog.save(tmp_path / "c.json")
    again = SchemaCatalog.load(tmp_path / "c.json")
    assert again.fk_edges() == tiny_catalog.fk_edges() and again.ddl("erp.so_line") == ddl


def test_ddl_comment_does_not_swallow_comma(tiny_catalog: SchemaCatalog) -> None:
    ddl = tiny_catalog.ddl("erp.cust_mst")
    line = next(x for x in ddl.splitlines() if "open_dt" in x)
    assert line.split("--")[0].rstrip().endswith(",")


def test_table_doc_builder_caps_neighbours(tiny_catalog: SchemaCatalog) -> None:
    b = TableDocBuilder(tiny_catalog)
    doc = b.build("erp.cust_mst", TableDocOpts(layout="legacy"))
    assert "cust mst" in doc and "Account open date" in doc and "e.g." in doc
    assert "related tables: cust_tier" in doc  # outgoing first
    capped = b.build("erp.cust_mst", TableDocOpts(max_neighbors=1, layout="legacy"))
    assert capped.splitlines()[-1] == "related tables: cust_tier"
    bare = b.build(
        "erp.cust_mst",
        TableDocOpts(descriptions=False, samples=0, fk_neighbors=False, layout="legacy"),
    )
    assert "Account open date" not in bare and "e.g." not in bare and "related" not in bare


def test_bird_description_csv_latin1(tmp_path: Path) -> None:
    d = tmp_path / "database_description"
    d.mkdir()
    (d / "Schools.csv").write_bytes(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        "CDSCode,CDSCode,code caf\xe9,text,\n".encode("latin-1")
    )
    out = load_bird_descriptions(d)
    assert out["schools"]["columns"]["cdscode"] == "code café"


def test_bird_loader(tmp_path: Path, tiny_db: Path) -> None:
    (tmp_path / "dev.json").write_text(
        json.dumps(
            [
                {
                    "question_id": 3,
                    "db_id": "Tiny",
                    "question": "q?",
                    "evidence": "e",
                    "SQL": "SELECT * FROM so_hdr JOIN cust_mst USING (cust_id)",
                    "difficulty": "simple",
                }
            ]
        )
    )
    ex = BirdLoader(tmp_path).load("dev")[0]
    assert ex.qid == "bird-3" and ex.db_id == "tiny" and ex.n_gold == 2
    assert ex.gold_tables == ["tiny.cust_mst", "tiny.so_hdr"]


def test_erp_loader_reextracts_gold(tmp_path: Path) -> None:
    p = tmp_path / "q.jsonl"
    p.write_text(
        json.dumps(
            {
                "qid": "erp-1",
                "question": "q",
                "gold_sql": "SELECT * FROM cust_mst",
                "gold_tables": ["wrong"],
                "gold_rule_ids": ["a#b"],
                "has_join_table": True,
            }
        )
    )
    ex = ErpLoader(p).load()[0]
    assert ex.gold_tables == ["erp.cust_mst"] and ex.has_join_table and ex.gold_rule_ids == ["a#b"]


def test_erp_generator_small_is_deterministic(tmp_path: Path) -> None:
    gen = ERPGenerator(n_customers=40, n_orders=150, n_items=50)
    a = gen.build(tmp_path / "a.sqlite", seed=1, dictionary_path=tmp_path / "d.json")
    gen.build(tmp_path / "b.sqlite", seed=1)
    assert a["tables"] >= 300
    cat = SchemaCatalog.from_erp(tmp_path / "a.sqlite", tmp_path / "d.json", n_samples=1)
    assert len(cat) >= 300
    # traps and join tables exist; one FK is left undeclared on purpose
    assert {"erp.cust_mst_bak", "erp.stg_ar_inv_hdr", "erp.tmp_so_hdr", "erp.cust_rep_xref"} <= set(
        cat.ids()
    )
    so_fks = {fk.column for fk in cat.get("erp.so_hdr").fks}
    assert "cust_id" in so_fks and "rep_id" not in so_fks
    import sqlite3

    def dump(p: Path) -> list:
        c = sqlite3.connect(p)
        return c.execute("SELECT * FROM so_line ORDER BY so_id, line_no").fetchall()

    assert dump(tmp_path / "a.sqlite") == dump(tmp_path / "b.sqlite")
    assert (
        json.loads((tmp_path / "d.json").read_text())["cust_mst"]["description"]
        == "Customer master"
    )


def test_catalog_paths_portable(tmp_path: Path) -> None:
    from schemascout.catalog.schema_catalog import REPO_ROOT

    cat = SchemaCatalog()
    cat.db_paths = {"erp": REPO_ROOT / "data" / "erp" / "erp.sqlite", "x": tmp_path / "x.sqlite"}
    cat.save(tmp_path / "c.json")
    saved = json.loads((tmp_path / "c.json").read_text())["db_paths"]
    assert saved["erp"] == "data/erp/erp.sqlite" and Path(saved["x"]).is_absolute()
    assert (
        SchemaCatalog.load(tmp_path / "c.json").db_paths["erp"] == REPO_ROOT / "data/erp/erp.sqlite"
    )
