from pathlib import Path

from schemascout.models import Example
from schemascout.rules import EvidenceProvider, RuleChunker, RuleRetriever, format_rules


def _write_rules(tmp_path: Path) -> list[Path]:
    a = tmp_path / "payment_extension.md"
    a.write_text(
        "# Payment extension policy\n## Eligibility\nOpen 2+ years, tier Gold.\n"
        "## Limits\nAt most two approved extensions.\n"
    )
    b = tmp_path / "freight.md"
    b.write_text("# Freight\nIntro text.\n## Free freight\nOrders above 1000 ship free.\n")
    return [a, b]


def test_chunker_ids_and_titles(tmp_path: Path) -> None:
    chunks = RuleChunker().chunk(_write_rules(tmp_path))
    ids = [c.rule_id for c in chunks]
    assert ids == [
        "freight#intro",
        "freight#free-freight",
        "payment_extension#eligibility",
        "payment_extension#limits",
    ]
    assert chunks[2].title == "Payment extension policy — Eligibility"
    assert chunks[2].source_file == "payment_extension.md"


def test_retriever_and_evidence_provider(tmp_path: Path, fake_encoder) -> None:
    chunks = RuleChunker().chunk(_write_rules(tmp_path))
    rr = RuleRetriever(chunks, fake_encoder)
    top = rr.retrieve("which orders ship with free freight", 1)
    assert top[0].rule_id == "freight#free-freight"
    ep = EvidenceProvider(rr, k=2)
    erp = Example(
        qid="e", source="erp", db_id="erp", question="extension eligibility gold", gold_sql=""
    )
    text = ep.get(erp)
    assert "[payment_extension#eligibility]" in text and len(ep.chunks(erp)) == 2
    bird = Example(qid="b", source="bird", db_id="x", question="q", evidence="given", gold_sql="")
    assert ep.get(bird) == "given" and ep.chunks(bird) == []
    assert format_rules([]) == ""
