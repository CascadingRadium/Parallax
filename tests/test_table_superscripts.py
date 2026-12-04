"""Preserve raised digits without turning ordinary numbers into powers."""

import copy
import runpy
from pathlib import Path

helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "table_superscripts.py"))
restore_cell = helpers["restore_cell"]
restore_tables = helpers["restore_tables"]


def glyphs(text, raised_from=None):
    return [
        dict(
            c=c,
            flags=1 if raised_from is not None and i >= raised_from else 0,
            size=7 if raised_from is not None and i >= raised_from else 10,
            origin=(i * 5, 96 if raised_from is not None and i >= raised_from else 100),
        )
        for i, c in enumerate(text)
    ]


def test_recovers_single_and_multidigit_superscripts():
    assert restore_cell("108", glyphs("108", 2))[0] == "10^{8}"
    assert restore_cell("1.0 · 1020", glyphs("1.0·1020", 6))[0] == "1.0 · 10^{20}"
    assert restore_cell("n2", glyphs("n2", 1))[0] == "n^{2}"


def test_plain_numbers_and_mismatched_source_are_unchanged():
    assert restore_cell("108", glyphs("108"))[0] == "108"
    assert restore_cell("1024", glyphs("1024"))[0] == "1024"
    assert restore_cell("1020", glyphs("1021", 2)) == ("1020", "source_text_mismatch")


def test_superscript_flag_requires_raised_smaller_glyphs():
    source = glyphs("108", 2)
    source[-1].update(size=10, origin=(10, 100))
    assert restore_cell("108", source)[0] == "108"


def test_pdf_cell_recovery_is_audited_and_does_not_modify_native_json(tmp_path):
    import pymupdf

    pdf = tmp_path / "powers.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), "10", fontsize=12)
        x = 72 + pymupdf.get_text_length("10", fontsize=12)
        page.insert_text((x, 95), "8", fontsize=8)
        page.insert_text((150, 100), "108", fontsize=12)
        doc.save(pdf)
    cells = [
        dict(text="108", start_row_offset_idx=0, start_col_offset_idx=i, bbox=dict(l=left, t=80, r=right, b=105, coord_origin="TOPLEFT"))
        for i, (left, right) in enumerate([(70, 100), (145, 180)])
    ]
    native = {"tables": [{"self_ref": "#/tables/0", "prov": [{"page_no": 1}], "data": {"table_cells": cells}}]}
    original = copy.deepcopy(native)
    restored, audit = restore_tables(native, pdf)
    assert native == original
    assert [c["text"] for c in restored["tables"][0]["data"]["table_cells"]] == ["10^{8}", "108"]
    assert len(audit) == 1
    assert audit[0]["original"] == "108"
    assert audit[0]["status"] == "restored"
