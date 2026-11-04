import json

from schemascout.utils.caching import DiskCache
from schemascout.utils.config import Config
from schemascout.utils.tracer import Tracer, read_jsonl, run_metadata


def test_config_merge_and_hash(tmp_path) -> None:
    base = Config.load()
    assert base.k == 5 and base.llm.temperature == 0 and base.seed == 42
    over = tmp_path / "o.yaml"
    over.write_text("fusion: {beta: 0.25}\nk: 10\n")
    cfg = Config.load(over, **{"structure.fk_lambda": 0.1})
    assert cfg.fusion.beta == 0.25 and cfg.fusion.gamma == 0.5  # deep merge keeps gamma
    assert cfg.k == 10 and cfg.structure.fk_lambda == 0.1
    assert (
        cfg.hash() != base.hash()
        and cfg.hash() == Config.load(over, **{"structure.fk_lambda": 0.1}).hash()
    )
    # index hash ignores settings that do not change indexes
    assert cfg.index_hash() == base.index_hash()


def test_disk_cache(tmp_path) -> None:
    c = DiskCache(tmp_path, "x")
    k = DiskCache.key("model", "prompt", {"t": 0})
    assert c.get(k) is None
    c.set(k, {"text": "hi"})
    assert DiskCache(tmp_path, "x").get(k) == {"text": "hi"}


def test_tracer_writes_meta(tmp_path) -> None:
    meta = run_metadata(Config.load(), kind="test")
    with Tracer(tmp_path / "run.jsonl", meta) as tr:
        tr.write({"qid": "a"})
    assert read_jsonl(tmp_path / "run.jsonl") == [{"qid": "a"}]
    saved = json.loads((tmp_path / "run.meta.json").read_text())
    assert saved["config_hash"] == Config.load().hash() and "git_commit" in saved
