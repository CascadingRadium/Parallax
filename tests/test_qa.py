import json

import pytest

from parallax.qa import QA, QASet
from parallax.rag.provenance import Evidence, page_recall


def qa(id_, *gold, answers=()):
    return QA(id_, f"question {id_}?", list(answers), [Evidence(d, tuple(p)) for d, *p in gold])


def test_hop_types():
    assert qa("1", ("a.pdf", 1)).hop_type == "single"
    assert qa("2", ("a.pdf", 1), ("a.pdf", 2)).hop_type == "cross-page"
    assert qa("3", ("a.pdf", 1, 2)).hop_type == "cross-page"
    assert qa("4", ("a.pdf", 1), ("b.pdf", 1)).hop_type == "cross-document"
    assert qa("5").hop_type == "unknown"


def test_gold_pages_documents_and_answer():
    q = qa("1", ("a.pdf", 1, 2), ("b.pdf", 5), answers=["yes", "y"])
    assert q.gold_pages == {("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 5)}
    assert q.documents == {"a.pdf", "b.pdf"} and q.answer == "yes"
    assert qa("2").answer is None and qa("2").gold_pages == set()


def test_save_and_load_roundtrip(tmp_path):
    qs = QASet([qa("1", ("a.pdf", 3)), qa("2", ("a.pdf", 1), ("b.pdf", 2))], "dev")
    qs.save(tmp_path / "q.jsonl")
    back = QASet.load(tmp_path / "q.jsonl", "dev")
    assert len(back) == 2 and back[1].evidence == qs[1].evidence and back[0].gold_pages == {("a.pdf", 3)}


def test_load_reads_the_older_evidence_format(tmp_path):
    row = {"id": "dev/0", "question": "q?", "answers": ["a"], "evidence": [{"document": "x.pdf", "page": 7}], "meta": {"domain": "d"}}
    (tmp_path / "old.jsonl").write_text(json.dumps(row) + "\n")
    q = QASet.load(tmp_path / "old.jsonl")[0]
    assert q.evidence == [Evidence("x.pdf", (7,))] and q.meta == {"domain": "d"}


def test_load_skips_blank_lines(tmp_path):
    row = json.dumps({"id": "1", "question": "q", "answers": [], "evidence": [], "meta": {}})
    (tmp_path / "q.jsonl").write_text(f"{row}\n\n  \n{row}\n")
    assert len(QASet.load(tmp_path / "q.jsonl")) == 2


def test_sample_is_reproducible_and_only_picks_questions_with_gold():
    qs = QASet([qa(str(i), ("a.pdf", i)) for i in range(50)] + [qa("nogold")])
    a, b = qs.sample(10, seed=3), qs.sample(10, seed=3)
    assert [q.id for q in a] == [q.id for q in b] and len(a) == 10
    assert [q.id for q in qs.sample(10, seed=4)] != [q.id for q in a]
    assert "nogold" not in {q.id for q in qs.sample(100)} and len(qs.sample(1000)) == 50


def test_sample_respects_the_available_pdfs():
    qs = QASet([qa("1", ("have.pdf", 1)), qa("2", ("missing.pdf", 1)), qa("3", ("have.pdf", 1), ("missing.pdf", 2))])
    assert {q.id for q in qs.sample(10, available={"have.pdf"})} == {"1"}


def test_canonicalized_renames_gold_documents_and_merges_duplicates():
    qs = QASet([qa("1", ("copy.pdf", 3), ("orig.pdf", 3), ("other.pdf", 1))])
    out = qs.canonicalized({"copy.pdf": "orig.pdf"}.get and (lambda n: {"copy.pdf": "orig.pdf"}.get(n, n)))
    assert out[0].evidence == [Evidence("orig.pdf", (3,)), Evidence("other.pdf", (1,))]
    assert qs[0].evidence[0].document == "copy.pdf"            # the original set is untouched


def test_summaries_and_filter():
    qs = QASet([qa("1", ("a.pdf", 1)), qa("2", ("a.pdf", 1), ("a.pdf", 2)), qa("3", ("b.pdf", 1))], "dev")
    assert qs.by_hop_type() == {"single": 2, "cross-page": 1}
    assert qs.documents() == {"a.pdf", "b.pdf"} and QASet().documents() == set()
    assert len(qs.filter(lambda q: q.hop_type == "single")) == 2 and [q.id for q in qs] == ["1", "2", "3"]
    assert "dev" in repr(qs)


def test_page_recall():
    gold = {("a.pdf", 1), ("a.pdf", 2)}
    assert page_recall({("a.pdf", 1)}, gold) == 0.5
    assert page_recall(gold | {("x.pdf", 9)}, gold) == 1.0
    assert page_recall(set(), gold) == 0.0 and page_recall({("a.pdf", 1)}, set()) == 1.0
