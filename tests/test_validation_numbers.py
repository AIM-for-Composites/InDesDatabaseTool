"""Fix plan phase 3 (complaints A3, A6, B1-B6, C7): numbers are matched as
numbers, the quote is checked whole, short values need context."""

from __future__ import annotations

import fitz
import pytest

import extraction as E
from extraction import Extraction, Material, Property, verify_against_text


def _check(value_raw, page_text, *, page=1, quote="", unit="MPa",
           name="Tensile strength", pages=None):
    p = Property(section="Mechanical", property_name=name, value_raw=value_raw, unit=unit,
                 page=page, source_quote=quote)
    E._fill_numeric(p)
    verify_against_text(Extraction(materials=[Material(material_name="PEEK", properties=[p])]),
                        pages if pages is not None else [page_text])
    return p


def _readings(text):
    return [t.values for t in E._tokenize_numbers(E._normalize_text(text)) if not t.alt]


# --------------------------------------------------------------------------
# tokenizer: the three known misreads of the rebuild prototype
# --------------------------------------------------------------------------

def test_range_dash_is_not_a_minus():
    assert _readings("Tg 10-60 °C") == [(10.0,), (60.0,)]


def test_plus_minus_is_not_a_negative():
    assert _readings("5.0 ± 0.2") == [(5.0,), (0.2,)]
    assert _readings("±3") == [(3.0,)]


def test_multiplication_sign_is_not_a_digit():
    assert _readings("3.1 × 10^-8") == [(pytest.approx(3.1e-8),)]
    assert _readings("2 x 100 mm") == [(2.0,), (100.0,)]


def test_minus_after_text_is_a_sign_and_hyphen_after_letter_is_not():
    assert _readings("Tg: -18.0 °C") == [(-18.0,)]
    assert _readings("Ti-6Al-4V") == [(6.0,), (4.0,)]


# --------------------------------------------------------------------------
# B1 / B2 / B5 / B6: formatting no longer rejects a correct value
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value_raw, page_text", [
    ("1,200", "tensile strength 1200 MPa"),          # B1
    ("1200", "tensile strength 1,200 MPa"),          # B1
    ("1200", "tensile strength 1 200 MPa"),          # B1 (thin-space group)
    ("3.50", "tensile strength 3.5 MPa"),            # B2
    ("0.5", "tensile strength .5 MPa"),              # B2
    ("60", "tensile strength 10-60 MPa"),            # B6 range end
])
def test_formatting_variants_ground(value_raw, page_text):
    assert _check(value_raw, page_text).status == "ok"


def test_decimal_comma_grounds_both_ways():
    for value, page in (("0,496", "density 0.496 g/cm3"), ("0.496", "density 0,496 g/cm3")):
        p = _check(value, page, unit="g/cm3", name="Density")
        assert p.status == "ok", (value, page, p.flag_reason)


def test_b5_exponent_forms_ground():
    p = _check("3.1e-8", "permeability 3.1 × 10⁻⁸ m2/s", unit="m2/s", name="Permeability")
    assert p.status == "ok"
    p = _check("3.1 x 10^-8", "permeability 3.1e-8 m2/s", unit="m2/s", name="Permeability")
    assert p.status == "ok"


def test_b3_plus_minus_grounds_base_and_deviation_separately():
    assert _check("5.0 ± 0.2", "tensile strength 5.0 (0.2) MPa").status == "ok"
    assert _check("5.0 ± 0.2", "tensile strength 5.0 MPa, sd 0.3").status == "unverified"


def test_digit_boundaries_still_hold():
    assert _check("200", "tensile strength 1,200 MPa").status == "unverified"
    assert _check("1.2", "tensile strength 11.25 MPa").status == "unverified"
    assert _check("2410", "tensile strength 12410 MPa").status == "unverified"
    assert _check("-18", "tensile strength 18 MPa").status == "unverified"


# --------------------------------------------------------------------------
# B4 / B5 on a real PDF: raised spans are split off the number
# --------------------------------------------------------------------------

def _pdf_with_raised_marks() -> bytes:
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Tensile strength 776", fontsize=10)
    w = fitz.get_text_length("Tensile strength 776", fontsize=10)
    p.insert_text((72 + w, 96), "1", fontsize=6)
    p.insert_text((72 + w + 4, 100), " MPa", fontsize=10)
    p.insert_text((72, 140), "Permeability 3.1 x 10", fontsize=10)
    w2 = fitz.get_text_length("Permeability 3.1 x 10", fontsize=10)
    p.insert_text((72 + w2, 136), "-8", fontsize=6)
    p.insert_text((72 + w2 + 8, 140), " m2/s", fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def test_b4_footnote_mark_and_exponent_from_spans():
    pdf = _pdf_with_raised_marks()
    plain = fitz.open(stream=pdf, filetype="pdf")[0].get_text()
    assert "7761" in plain                                # the bug, as PyMuPDF reads it
    text, = E.pdf_page_texts(pdf)
    assert "7761" not in text and "776" in text and "10^-8" in text
    assert _check("776", "", pages=[text]).status == "ok"
    assert _check("3.1e-8", "", pages=[text], unit="m2/s", name="Permeability").status == "ok"


# --------------------------------------------------------------------------
# A6 / 3.5: the whole quote on the cited page; value inside it
# --------------------------------------------------------------------------

def test_value_inside_whole_quote_is_strongest_level():
    page = "Results. The tensile strength of the compo-\nsite was 2410 MPa at 23 °C."
    p = _check("2410", page, quote="The tensile strength of the composite was 2410 MPa")
    assert (p.status, p.evidence_level) == ("ok", "cited_page_in_quote")


def test_invented_quote_is_only_cited_page():
    # A6: the quote used to be ignored once the value was found
    p = _check("2410", "Table 3: tensile strength 2410 MPa",
               quote="The composite reached a tensile strength of 2410 MPa")
    assert (p.status, p.evidence_level) == ("ok", "cited_page")


def test_quote_with_ellipsis():
    page = "The tensile strength, measured on five specimens, was 2410 MPa."
    p = _check("2410", page, quote="The tensile strength ... was 2410 MPa")
    assert p.evidence_level == "cited_page_in_quote"


# --------------------------------------------------------------------------
# A3 / 3.6: short values need their unit or property word nearby
# --------------------------------------------------------------------------

def test_short_value_without_context_goes_to_review():
    # '2' is on the page only as 'Table 2'
    p = _check("2", "Table 2 lists the specimens used in this study.", unit="GPa",
               name="Tensile modulus")
    assert p.status == "short_value"
    assert p.evidence_level == "cited_page"
    assert "short_value_without_context" in p.flag_reason


def test_short_value_ply_angle_is_not_evidence():
    p = _check("45", "Laminates with a [0/45/90] layup were made.", unit="%",
               name="Elongation at break")
    assert p.status == "short_value"


@pytest.mark.parametrize("page", [
    "The tensile modulus was 2 GPa.",            # unit near the number
    "Tensile modulus (table) .... 2",            # property word near the number
])
def test_short_value_with_context_is_ok(page):
    assert _check("2", page, unit="GPa", name="Tensile modulus").status == "ok"


def test_short_value_in_quote_with_unit_is_ok():
    page = "x " * 100 + "Tg 89 °C by DSC" + " y" * 100
    p = _check("89", page, quote="Tg 89 °C", unit="°C", name="Tg")
    assert (p.status, p.evidence_level) == ("ok", "cited_page_in_quote")


def test_three_digit_value_needs_no_context():
    assert _check("143", "Table 2: 143").status == "ok"


# --------------------------------------------------------------------------
# C7 / 3.7: a text-poor cited page in a mixed PDF -> unchecked
# --------------------------------------------------------------------------

def test_text_poor_cited_page_is_unchecked():
    rich = "Introduction. " + "Composite laminates were tested. " * 20
    p = _check("2410", "", page=2, pages=[rich, "  12  "])
    assert (p.status, p.evidence_level) == ("unchecked", "unchecked")
    assert "text_poor_page" in p.flag_reason


def test_text_poor_page_that_has_the_value_is_fine():
    rich = "Introduction. " + "Composite laminates were tested. " * 20
    p = _check("2410", "", page=2, pages=[rich, "TS 2410 MPa"])
    assert p.status == "ok"
