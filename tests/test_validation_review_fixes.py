"""Regressions from the adversarial review of the 6 Oct 2026 validation batch.
Each test is the reviewer's repro."""

from __future__ import annotations

import sqlite3
import time

import pytest

import batch_ingest as bi
import extraction as E


def _check(value_raw, page_text, *, unit="MPa", name="Tensile strength", page=1, quote="",
           value_num=None):
    p = E.Property(section="Mechanical", property_name=name, value_raw=value_raw, unit=unit,
                   page=page, source_quote=quote, value_num=value_num)
    E._fill_numeric(p)
    E.verify_against_text(E.Extraction(materials=[E.Material(material_name="m", properties=[p])]),
                          [page_text] if isinstance(page_text, str) else page_text)
    return p


# 1: a range dash read as a minus must not make value_num -60 'printed'
def test_flipped_sign_on_range_end_is_a_mismatch():
    p = _check("10-60", "service temperature 10-60 °C", unit="°C",
               name="Service temperature", value_num=-60.0)
    assert p.status == "value_mismatch"


# 8: value_num must be the parsed value, not any number in the string
def test_deviation_returned_as_value_is_a_mismatch():
    p = _check("2410 ± 30", "tensile strength 2410 ± 30 MPa", value_num=30.0)
    assert p.status == "value_mismatch"


# 2: trailing zeros do not make a number distinctive
@pytest.mark.parametrize("value_raw, unit, name, page", [
    ("3.00", "GPa", "Tensile modulus", "Specimens were cut per ISO 527-3 from the plates."),
    ("20.0", "MPa", "Tensile strength", "Conditioned at 20 C for two days before testing."),
])
def test_trailing_zeros_count_as_short(value_raw, unit, name, page):
    assert _check(value_raw, page, unit=unit, name=name).status == "short_value"


def test_sig_digits():
    assert [E._sig_digits(s) for s in ("3.00", "20.0", "0.064", "100", "2.50", "60e-6")] == \
        [1, 2, 4, 3, 2, 3]


# 3: two table cells on two lines are two numbers
def test_table_cells_do_not_merge_into_thousands():
    assert _check("3250", "Specimen\nNo.\n3\n250\n12.5").status == "unverified"
    assert _check("1200", "tensile strength 1 200 MPa").status == "ok"     # same line: one number


# 4: a mantissa alone is not the number
def test_mantissa_without_exponent_does_not_ground():
    p = _check("7.53", "volume resistivity 7.53 x 10^13 ohm cm", unit="ohm cm",
               name="Volume resistivity")
    assert p.status == "unverified"
    q = _check("7.53 × 1013", "volume resistivity 7.53 x 10^13 ohm cm", unit="ohm cm",
               name="Volume resistivity", value_num=7.53e13)
    assert q.status == "ok", q.flag_reason


# 5: a one-letter unit is matched as a word
def test_one_letter_unit_needs_a_word_boundary():
    p = _check("2", "As shown in Table 2 the samples were dried.", unit="h", name="Drying time")
    assert p.status == "short_value"
    assert _check("2", "Samples were dried for 2 h at 80 C.", unit="h",
                  name="Drying time").status == "ok"


# 6: a huge exponent neither crashes nor hangs
def test_huge_exponent_does_not_crash():
    t0 = time.time()
    p = _check("2410", "tensile strength 2410 MPa; 1.5 x 10^309 and 1 x 10^9999999")
    assert p.status == "ok" and time.time() - t0 < 2.0


# 7: '1 200' is one printed number for value_mismatch too
def test_space_thousands_value_is_no_mismatch():
    assert E.value_mismatch(E.Property(section="", property_name="Tensile strength",
                                       value_raw="1 200", value_num=1200.0)) is None
    assert E.parse_value_raw("1 200")[0] == 1200.0


# 9: 'fig.5' is figure 5, not 0.5
def test_abbreviation_dot_is_not_a_decimal_point():
    vals = [t.values for t in E._tokenize_numbers("see fig.5 and eq.3")]
    assert vals == [(5.0,), (3.0,)]


# concern: a raised exponent after a bare 10 is kept
def test_raised_exponent_after_bare_ten():
    import fitz
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Fatigue life 10", fontsize=10)
    w = fitz.get_text_length("Fatigue life 10", fontsize=10)
    p.insert_text((72 + w, 96), "6", fontsize=6)
    p.insert_text((72 + w + 4, 100), " cycles", fontsize=10)
    text, = E.pdf_page_texts(doc.tobytes())
    assert "10^6" in text


# concern: a real hyphen broken at a line end still matches the quote
def test_hyphenated_word_at_line_end_matches_quote():
    page = "The epoxy-\nbased matrix gave a tensile strength of 2410 MPa."
    p = _check("2410", page, quote="The epoxy-based matrix gave a tensile strength of 2410 MPa")
    assert p.evidence_level == "cited_page_in_quote"


# concern: promote with a bad id, and failure tracking on a foreign connection
def test_promote_skips_unparseable_id(tmp_path):
    conn = bi.init_db(tmp_path / "m.sqlite")
    rows = [{"table_name": "Polymers", "id": v} for v in ("inf", "abc", "1e999")]
    assert bi.apply_review_rows(rows, lambda s, p: [], lambda s, p: 0, "?", "me") == 0


def test_failure_tracking_without_the_table():
    conn = sqlite3.connect(":memory:")
    assert bi.failed_attempts(conn, "x") == (0, "")
    bi.clear_failure(conn, "x")
    bi.record_failure(conn, __import__("pathlib").Path("a.pdf"), "x", "truncated")
    assert bi.failed_attempts(conn, "x") == (1, "truncated")
