"""Native Docling adaptation can be tested without model downloads."""

import runpy
from pathlib import Path

import pytest

native_features = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "docling_chunking_preview.py"))["native_features"]


def provenance(page=1, origin="BOTTOMLEFT"):
    return [{"page_no": page, "bbox": {"l": 10, "t": 180, "r": 90, "b": 120, "coord_origin": origin}}]


def sample_document():
    return {
        "pages": {"1": {"size": {"width": 100, "height": 200}}},
        "body": {
            "children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/groups/0"},
                {"$ref": "#/pictures/0"},
                {"$ref": "#/tables/0"},
                {"$ref": "#/texts/2"},
            ]
        },
        "groups": [{"self_ref": "#/groups/0", "children": [{"$ref": "#/texts/1"}, {"$ref": "#/texts/3"}]}],
        "texts": [
            {"self_ref": "#/texts/0", "label": "section_header", "level": 1, "text": "Results"},
            {"self_ref": "#/texts/1", "label": "text", "text": "Figure 1 shows improvement.", "prov": provenance()},
            {"self_ref": "#/texts/2", "label": "caption", "text": "Figure 1: Accuracy.", "prov": provenance()},
            {"self_ref": "#/texts/3", "label": "page_footer", "text": "1", "prov": provenance()},
        ],
        "pictures": [{"self_ref": "#/pictures/0", "label": "picture", "captions": [{"$ref": "#/texts/2"}], "prov": provenance()}],
        "tables": [
            {
                "self_ref": "#/tables/0",
                "label": "table",
                "prov": provenance(),
                "data": {
                    "num_rows": 2,
                    "num_cols": 2,
                    "table_cells": [
                        {
                            "text": "Score",
                            "start_row_offset_idx": 0,
                            "end_row_offset_idx": 1,
                            "start_col_offset_idx": 0,
                            "end_col_offset_idx": 2,
                        },
                        {
                            "text": "28.4",
                            "start_row_offset_idx": 1,
                            "end_row_offset_idx": 2,
                            "start_col_offset_idx": 0,
                            "end_col_offset_idx": 1,
                        },
                    ],
                },
            }
        ],
    }


def test_native_order_caption_grouping_and_coordinates():
    features, warnings = native_features(sample_document(), "sample.pdf")
    assert not warnings
    assert [f.type for f in features] == ["text", "image", "table"]
    assert [f.self_ref for f in features] == ["#/texts/1", "#/pictures/0", "#/tables/0"]
    assert features[1].text == "Figure 1: Accuracy."
    assert features[1].positions == ((1, (10.0, 20.0, 90.0, 80.0)),)
    assert all(f.heading == "Results" for f in features)
    assert features[2].rows == (("Score", "Score"), ("28.4", ""))


def test_missing_positions_are_visible_and_baseline_tolerates_them():
    document = sample_document()
    document["texts"][1]["prov"] = []
    features, warnings = native_features(document, "sample.pdf")
    assert features[0].pages == ()
    assert len(warnings) == 1
    baseline = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "chunking_preview.py"))["fixed_baseline"]
    assert baseline(features, 300)[0]["pages"] == [1]


def test_bad_cell_span_and_unknown_origin_are_rejected():
    document = sample_document()
    document["tables"][0]["data"]["table_cells"][0]["end_col_offset_idx"] = 3
    with pytest.raises(ValueError, match="invalid cell span"):
        native_features(document, "sample.pdf")
    document = sample_document()
    document["texts"][1]["prov"] = provenance(origin="UNKNOWN")
    with pytest.raises(ValueError, match="unsupported coordinate origin"):
        native_features(document, "sample.pdf")


def test_unenriched_formula_keeps_original_pdf_text():
    document = sample_document()
    document["texts"][1].update(label="formula", text="", orig="Attention(Q,K,V) = softmax(...)")
    features, warnings = native_features(document, "sample.pdf")
    assert features[0].type == "equation"
    assert features[0].text == "Attention(Q,K,V) = softmax(...)"
    assert features[0].latex == ""
    assert any("formula enrichment disabled" in w for w in warnings)
