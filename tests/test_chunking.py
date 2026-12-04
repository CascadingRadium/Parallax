"""Evidence boundaries, payload preservation, and attribution for the experimental chunker."""

import pytest

from parallax.parsing.chunking import chunk_features, chunk_features_integrity, split_text
from parallax.parsing.feature_store import Feature


def feature(seq, text="", **kwargs):
    return Feature(
        id=f"sample.pdf:{seq:06d}",
        pdf="sample.pdf",
        seq=seq,
        type=kwargs.pop("type", "text"),
        pages=kwargs.pop("pages", (1,)),
        text=text,
        **kwargs,
    )


def test_long_text_preserves_words_and_bounds():
    text = "First sentence is short.\n\n" + " ".join(f"word{i}" for i in range(21))
    parts = split_text(text, 7)
    assert " ".join(parts).split() == text.split()
    assert all(len(p.split()) <= 7 for p in parts)
    chunks = chunk_features([feature(1, text)], target_words=5, max_words=7)
    assert " ".join(c.text for c in chunks).split() == text.split()
    assert all(c.source_ids == ("sample.pdf:000001",) for c in chunks)


def test_larger_text_can_cross_page_and_section_but_not_document():
    features = [
        feature(1, "one"),
        feature(2, "two"),
        feature(3, "three", pages=(2,)),
        feature(4, "four", pages=(2,), heading="Results"),
        Feature(id="other.pdf:000001", pdf="other.pdf", seq=1, type="text", pages=(2,), text="five", heading="Results"),
    ]
    chunks = chunk_features_integrity(features)
    assert [c.text for c in chunks] == ["one\n\ntwo\n\nthree\n\nfour", "five"]
    assert chunks[0].source_ids == tuple(f.id for f in features[:4])
    assert chunks[0].pages == (1, 2)
    assert chunks[0].section == ()  # Do not mislabel a chunk spanning different sections.


def test_original_strategy_keeps_page_and_section_boundaries():
    features = [feature(1, "one"), feature(2, "two"), feature(3, "three", pages=(2,)), feature(4, "four", pages=(2,), heading="Results")]
    chunks = chunk_features(features)
    assert [c.text for c in chunks] == ["one\n\ntwo", "three", "four"]


def test_strategies_are_swappable_and_do_not_mutate_shared_input():
    import copy
    import inspect

    assert list(inspect.signature(chunk_features).parameters) == list(inspect.signature(chunk_features_integrity).parameters)
    features = [
        feature(1, "First paragraph."),
        feature(2, "Second paragraph.", pages=(2,)),
        feature(3, "Table 1: Scores.", type="table", rows=(("10^{8}", "1024"),), image="table.png"),
    ]
    original = copy.deepcopy(features)
    results = [chunker(features, target_words=800, max_words=1200) for chunker in (chunk_features, chunk_features_integrity)]
    assert [len(chunks) for chunks in results] == [3, 2]
    assert results[0][-1].rows == results[1][-1].rows == features[-1].rows
    assert results[0][-1].image == results[1][-1].image == features[-1].image
    assert features == original


def test_visuals_are_atomic_and_context_does_not_become_target_provenance():
    text = feature(1, "Figure 1 shows the encoder.", heading="Architecture")
    image = feature(2, "Figure 1: Encoder.", type="image", heading="Architecture", image="figure.png")
    table = feature(3, "Table 1: Scores.", type="table", rows=(("Model", "Score"), ("A", "42")))
    chunks = chunk_features([text, image, table])
    assert [c.kind for c in chunks] == ["text", "image", "table"]
    assert chunks[1].source_ids == (image.id,)
    assert chunks[1].context_ids == (text.id,)
    assert chunks[1].image == "figure.png"
    assert chunks[2].rows == table.rows
    assert chunks[2].context_ids == ()


def test_context_does_not_match_other_page_or_figure_number():
    features = [
        feature(1, "Figure 10 is useful."),
        feature(2, "Figure 1 is elsewhere.", pages=(2,)),
        feature(3, "Figure 1: Caption.", type="image"),
    ]
    assert chunk_features(features)[-1].context_ids == ()


def test_empty_and_invalid_budgets():
    assert chunk_features([]) == []
    with pytest.raises(ValueError):
        chunk_features([], target_words=10, max_words=5)
    with pytest.raises(ValueError):
        split_text("hello", 0)


def test_positions_and_stable_ids():
    features = [feature(1, "one", positions=((1, (0.0, 1.0, 2.0, 3.0)),)), feature(2, "two", positions=((1, (4.0, 5.0, 6.0, 7.0)),))]
    chunks = chunk_features(features)
    assert chunks == chunk_features(features)
    assert chunks[0].positions == features[0].positions + features[1].positions


def test_large_visual_payloads_ignore_text_budget():
    table = feature(1, "Table 1: Values.", type="table", rows=tuple((str(i), "108") for i in range(100)), image="table.png")
    image = feature(2, "Figure 1: " + "caption " * 20, type="image", image="figure.png")
    chunks = chunk_features([table, image], target_words=3, max_words=5)
    assert len(chunks) == 2
    assert chunks[0].rows == table.rows
    assert chunks[0].image == table.image
    assert chunks[1].text == image.text
    assert chunks[1].image == image.image


def test_pdf_preview_retains_vector_figure_and_source_file(tmp_path, monkeypatch):
    import hashlib
    import json
    import runpy
    from pathlib import Path

    import pymupdf

    pdf = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "1 Results")
        page.draw_rect((72, 100, 220, 200), color=(0, 0, 0))
        page.insert_text((72, 220), "Figure 1: A diagram.")
        page.insert_text((72, 260), "Figure 1 shows a rectangle.")
        doc.save(pdf)
    original = hashlib.sha256(pdf.read_bytes()).hexdigest()
    output = tmp_path / "preview"
    monkeypatch.setattr("sys.argv", ["chunking_preview.py", str(pdf), "--output", str(output)])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "chunking_preview.py"), run_name="__main__")
    result = json.loads((output / "chunks.json").read_text())
    image = next(c for c in result["layout_chunks"] if c["kind"] == "image")
    assert (output / image["image"]).exists()
    assert image["text"] == "Figure 1: A diagram."
    assert image["context"] == "Figure 1 shows a rectangle."
    assert image["context_ids"] != image["source_ids"]
    assert (output / "preview.html").exists()
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == original == result["sha256"]
