"""Regression tests for docs/validation_complaints_20261006.md.

Each test names the complaint it pins (A1, A2, ...). Inputs are the repro
strings from the complaint list.
"""

from __future__ import annotations

import pytest

from extraction import (
    Extraction,
    Material,
    Property,
    _normalize_text,
    canonicalize,
    parse_value_raw,
    value_mismatch,
    value_numbers,
    verify_against_text,
)


def _ext(*props: Property) -> Extraction:
    return Extraction(materials=[Material(material_name="PEEK", material_class="Polymer",
                                          properties=list(props))])


def _prop(**kw) -> Property:
    base = dict(section="Mechanical", property_name="Tensile strength", value_raw="2410",
                unit="MPa", page=1, value_num=2410.0)
    base.update(kw)
    return Property(**base)


# --------------------------------------------------------------------------
# A1: value_num must be the printed value_raw
# --------------------------------------------------------------------------

def test_a1_transposed_value_num_is_value_mismatch():
    p = _prop(value_raw="2410", value_num=2140.0)
    verify_against_text(_ext(p), ["tensile strength 2410 MPa"])
    assert p.status == "value_mismatch"
    assert "value_num=2140" in p.flag_reason


def test_a1_agreeing_numbers_pass():
    assert value_mismatch(_prop(value_raw="2,410", value_num=2410.0)) is None
    assert value_mismatch(_prop(value_raw="5.0 ± 0.2", value_num=5.0,
                                value_min=4.8, value_max=5.2)) is None
    assert value_mismatch(_prop(value_raw="100-120", value_num=None,
                                value_min=100.0, value_max=120.0)) is None
    # a midpoint inside a printed range is the model's choice, not an error
    assert value_mismatch(_prop(value_raw="100-120", value_num=110.0)) is None
    assert value_mismatch(_prop(value_raw="≤ −18.0", value_num=-18.0)) is None


def test_a1_wrong_range_end_and_lost_sign_are_mismatches():
    assert value_mismatch(_prop(value_raw="100-120", value_num=None,
                                value_min=100.0, value_max=210.0))
    assert value_mismatch(_prop(value_raw="−18.0", value_num=18.0))


def test_a1_number_without_any_printed_number():
    assert value_mismatch(_prop(value_raw="excellent", value_num=5.0)) == \
        "value_mismatch:no_number_in_value_raw"
    assert value_mismatch(_prop(value_raw="excellent", value_num=None)) is None


# --------------------------------------------------------------------------
# A2: no text layer -> unchecked, never ok
# --------------------------------------------------------------------------

def test_a2_no_text_is_unchecked():
    p = _prop()
    verify_against_text(_ext(p), [])
    assert p.status == "unchecked"


# --------------------------------------------------------------------------
# A10: bare temperature -> unit_review:missing_unit (guess kept)
# --------------------------------------------------------------------------

def test_a10_bare_temperature_goes_to_review_but_keeps_guess():
    p = _prop(section="Thermal", property_name="Glass transition temperature",
              value_raw="143", value_num=143.0, unit="")
    unit_canonical, value_si, problem = canonicalize(p)
    assert problem == "unit_review:missing_unit"
    assert value_si == pytest.approx(416.15)
    verify_against_text(_ext(p), ["glass transition temperature 143"])
    assert p.status == "unit_review"


def test_a10_temperature_with_unit_is_clean():
    p = _prop(section="Thermal", property_name="Tg", value_raw="143", value_num=143.0,
              unit="°C")
    assert canonicalize(p)[2] is None


# --------------------------------------------------------------------------
# A13: scientific notation and decimal comma in the fallback parser
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw, num", [
    ("2.5 x 10^3", 2500.0),
    ("2.5 × 10^3", 2500.0),
    ("2.5×10³", 2500.0),
    ("3.1 × 10⁻⁸", 3.1e-8),
    ("3.1×10-8", 3.1e-8),
    ("0,496", 0.496),
    ("3,5", 3.5),
    ("12,75", 12.75),
    ("1,200", 1200.0),       # thousands stays thousands
    ("776¹", 776.0),         # footnote mark is not an exponent
])
def test_a13_parse(raw, num):
    assert parse_value_raw(raw)[0] == pytest.approx(num)


def test_a13_dimensions_are_not_exponents():
    assert parse_value_raw("2 x 100")[0] == 2.0
    assert parse_value_raw("2 x 10 mm")[0] == 2.0


def test_a13_value_numbers_skip_unit_digits():
    assert value_numbers("12 kJ/m2") == [12.0]
    assert value_numbers("2410 MPa") == [2410.0]


# --------------------------------------------------------------------------
# B8: every check runs, every reason is kept
# --------------------------------------------------------------------------

def test_b8_ungrounded_row_still_reports_unit_problem():
    p = _prop(section="Thermal", property_name="Tg", value_raw="143", value_num=143.0,
              unit="%")
    verify_against_text(_ext(p), ["nothing relevant here"])
    assert p.status == "unverified"
    assert "value_not_in_pdf_text" in p.flag_reason
    assert "unit_review:bad_temp_unit:%" in p.flag_reason


def test_b8_mismatch_outranks_grounding_and_range():
    p = _prop(value_raw="2410", value_num=99999.0)
    verify_against_text(_ext(p), ["no number"])
    assert p.status == "value_mismatch"
    assert "value_not_in_pdf_text" in p.flag_reason
    assert "out_of_range" in p.flag_reason


# --------------------------------------------------------------------------
# A4 / A5: weak grounding paths are review statuses
# --------------------------------------------------------------------------

def test_a4_value_on_other_page_is_off_page():
    p = _prop(value_raw="2410", page=2)
    verify_against_text(_ext(p), ["intro", "nothing", "tensile strength 2410 MPa"])
    assert p.status == "off_page"


def test_a5_quote_must_contain_the_value():
    # a generic opening found on the page is no evidence for the number
    p = _prop(value_raw="2410", source_quote="The tensile strength of the composite was 2140 MPa")
    verify_against_text(_ext(p), ["The tensile strength of the composite was measured."])
    assert p.status == "unverified"


# --------------------------------------------------------------------------
# A9: a unit inside value_raw must not turn the number into a substring needle
# --------------------------------------------------------------------------

def test_a9_value_with_unit_grounds_on_digit_boundaries():
    p = _prop(value_raw="2410 MPa")
    verify_against_text(_ext(p), ["tensile strength 12410 MPa"])
    assert p.status == "unverified"
    q = _prop(value_raw="2410 MPa")
    verify_against_text(_ext(q), ["tensile strength 2410 MPa"])
    assert q.status == "ok"
