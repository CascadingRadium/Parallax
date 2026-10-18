import hashlib

import pytest

from helpers import pdf_bytes
from parallax.corpus import Corpus, pdf_name


@pytest.mark.parametrize("given, stored", [("a.pdf", "a.pdf"), ("A.PDF", "A.pdf"), ("x.v2.Pdf", "x.v2.pdf"), ("123.pdf", "123.pdf")])
def test_pdf_name_normalises_the_extension(given, stored):
    assert pdf_name(given) == stored


@pytest.mark.parametrize("bad", ["", ".", "..", ".pdf", "...pdf", "../x.pdf", "a/b.pdf", "/abs.pdf", "notes.txt", "noext", "x/.."])
def test_pdf_name_rejects_unsafe_or_non_pdf_names(bad):
    with pytest.raises(ValueError):
        pdf_name(bad)


def test_add_bytes_and_listing_is_sorted(tmp_path):
    c = Corpus(tmp_path / "pdfs")
    c.add_bytes("b.pdf", b"%PDF-b")
    c.add_bytes("a.pdf", b"%PDF-a")
    (c.root / "notes.txt").write_text("ignored")
    assert c.names() == ["a.pdf", "b.pdf"] and len(c) == 2
    assert "a.pdf" in c and "notes.txt" not in c
    assert [p.name for p in c] == ["a.pdf", "b.pdf"]


def test_uppercase_extension_is_stored_where_the_corpus_can_see_it(tmp_path):
    c = Corpus(tmp_path)
    assert c.add_bytes("REPORT.PDF", b"%PDF-x") == "REPORT.pdf"
    assert c.names() == ["REPORT.pdf"]


def test_add_rejects_non_pdfs(tmp_path):
    c = Corpus(tmp_path / "pdfs")
    with pytest.raises(ValueError):
        c.add_bytes("x.pdf", b"hello")
    src = tmp_path / "src.pdf"
    src.write_bytes(b"not a pdf")
    with pytest.raises(ValueError):
        c.add_file(src)
    assert c.names() == []


def test_add_file_copies_and_can_rename(tmp_path):
    src = tmp_path / "orig.pdf"
    src.write_bytes(pdf_bytes("hi"))
    c = Corpus(tmp_path / "pdfs")
    assert c.add_file(src) == "orig.pdf"
    assert c.add_file(src, "renamed.pdf") == "renamed.pdf"
    assert src.exists() and c.names() == ["orig.pdf", "renamed.pdf"]


def test_path_traversal_through_add_is_refused(tmp_path):
    c = Corpus(tmp_path / "pdfs")
    with pytest.raises(ValueError):
        c.add_bytes("../escape.pdf", b"%PDF")
    assert not (tmp_path / "escape.pdf").exists()


def test_subset_view_ignores_unknown_names(tmp_path):
    c = Corpus(tmp_path)
    for n in "abc":
        c.add_bytes(f"{n}.pdf", f"%PDF-{n}".encode())
    sub = c.subset(["c.pdf", "a.pdf", "zzz.pdf"])
    assert sub.names() == ["a.pdf", "c.pdf"] and len(sub) == 2 and "b.pdf" not in sub


def test_aliases_are_byte_identical_copies_and_the_first_name_is_the_original(tmp_path):
    c = Corpus(tmp_path)
    c.add_bytes("d.pdf", b"%PDF-same")
    c.add_bytes("a.pdf", b"%PDF-same")
    c.add_bytes("b.pdf", b"%PDF-same")
    c.add_bytes("c.pdf", b"%PDF-other")
    assert c.aliases() == {"b.pdf": "a.pdf", "d.pdf": "a.pdf"}
    assert c.canonical("d.pdf") == "a.pdf" and c.canonical("c.pdf") == "c.pdf" and c.canonical("unknown.pdf") == "unknown.pdf"
    assert c.unique_names() == ["a.pdf", "c.pdf"]


def test_same_size_but_different_bytes_is_not_an_alias(tmp_path):
    c = Corpus(tmp_path)
    c.add_bytes("a.pdf", b"%PDF-aaaa")
    c.add_bytes("b.pdf", b"%PDF-bbbb")
    assert c.aliases() == {}


def test_only_same_size_files_are_hashed(tmp_path, monkeypatch):
    c = Corpus(tmp_path)
    c.add_bytes("a.pdf", b"%PDF-1")
    c.add_bytes("b.pdf", b"%PDF-22")
    c.add_bytes("c.pdf", b"%PDF-333")           # three different sizes: nothing needs hashing
    calls = []
    real = hashlib.sha256
    monkeypatch.setattr(hashlib, "sha256", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert c.aliases() == {} and calls == []


def test_a_subset_sees_the_whole_folders_aliases(tmp_path):
    c = Corpus(tmp_path)
    c.add_bytes("a.pdf", b"%PDF-same")
    c.add_bytes("b.pdf", b"%PDF-same")
    assert c.subset(["b.pdf"]).aliases() == {"b.pdf": "a.pdf"}
    assert c.subset(["b.pdf"]).unique_names() == []
    shared = Corpus(tmp_path)                    # computed once in the parent, reused by views
    shared.aliases()
    assert shared.subset(["a.pdf"])._aliases is shared._aliases


def test_adding_a_file_refreshes_the_aliases(tmp_path):
    c = Corpus(tmp_path)
    c.add_bytes("a.pdf", b"%PDF-x")
    assert c.aliases() == {}
    c.add_bytes("b.pdf", b"%PDF-x")
    assert c.aliases() == {"b.pdf": "a.pdf"}


def test_repr(tmp_path):
    assert "0 PDFs" in repr(Corpus(tmp_path))
