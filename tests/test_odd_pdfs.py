"""Fix plan 6.8: small PDFs with the layouts that broke parsing before.

Each fixture is built with PyMuPDF at test time and read through the real
path (pdf_page_texts -> verify_against_text). Every new parsing bug should
add one here.
"""

from __future__ import annotations

import fitz
import pytest

import extraction as E

FILLER = ("Carbon fibre reinforced thermoplastic laminates were manufactured and "
          "characterised in this study. ") * 4


def _pdf(build) -> list[str]:
    doc = fitz.open()
    build(doc)
    data = doc.tobytes()
    doc.close()
    return E.pdf_page_texts(data)


def _check(pages, name, value_raw, unit, page, quote=""):
    p = E.Property(section="Mechanical", property_name=name, value_raw=value_raw, unit=unit,
                   page=page, source_quote=quote)
    E._fill_numeric(p)
    E.verify_against_text(E.Extraction(materials=[E.Material(material_name="m", properties=[p])]),
                          pages)
    return p


def _box(page, rect, text, size=9, rotate=0):
    rc = page.insert_textbox(fitz.Rect(*rect), text, fontsize=size, rotate=rotate)
    assert rc >= 0, "fixture text did not fit"


def test_two_column_page():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 290, 800),
             FILLER + "The tensile strength of the laminate was 2410 MPa, measured on "
             "five specimens.")
        _box(p, (310, 40, 560, 800),
             "The flexural modulus reached 121.5 GPa in the fibre direction. " + FILLER)
    pages = _pdf(build)
    a = _check(pages, "Tensile strength", "2410", "MPa", 1,
               "The tensile strength of the laminate was 2410 MPa")
    b = _check(pages, "Flexural modulus", "121.5", "GPa", 1,
               "The flexural modulus reached 121.5 GPa in the fibre direction")
    assert (a.status, a.evidence_level) == ("ok", "cited_page_in_quote")
    assert (b.status, b.evidence_level) == ("ok", "cited_page_in_quote")


def test_rotated_table():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 200), FILLER)
        _box(p, (100, 250, 400, 800),
             "Table 3. Laminate properties\nCompressive strength 1124 MPa\n"
             "Compressive modulus 61.7 GPa", rotate=90)
    pages = _pdf(build)
    p = _check(pages, "Compressive strength", "1124", "MPa", 1, "Compressive strength 1124 MPa")
    assert p.status == "ok"


def test_scanned_appendix_is_unchecked():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 800), FILLER * 2 + "Results are given in the appendix.")
        scan = doc.new_page()
        pm = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 400), False)
        pm.clear_with(230)
        scan.insert_image(fitz.Rect(30, 40, 565, 800), stream=pm.tobytes("png"))
    pages = _pdf(build)
    assert not E._is_scanned(pages)                       # the whole PDF is digital
    p = _check(pages, "Tensile strength", "2410", "MPa", 2, "tensile strength 2410 MPa")
    assert (p.status, p.evidence_level) == ("unchecked", "unchecked")
    assert "text_poor_page" in p.flag_reason


def test_decimal_comma():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 800), FILLER + "Die Dichte betrug 1,601 g/cm3 und der "
             "Faservolumengehalt 0,58.")
    pages = _pdf(build)
    # the page writes decimals with a comma ('0,58'), so its '1,601' grounds 1.601
    assert _check(pages, "Density", "1.601", "g/cm3", 1).status == "ok"
    # copied as printed, '1,601' parses as thousands (the plan keeps '1,234'
    # as thousands); 1601 g/cm3 is then caught by the range check
    assert _check(pages, "Density", "1,601", "g/cm3", 1).status == "out_of_range"


def test_thousands_page_keeps_thousands():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 800), FILLER + "The tensile strength was 1,200 MPa.")
    pages = _pdf(build)
    assert _check(pages, "Tensile strength", "1200", "MPa", 1).status == "ok"
    assert _check(pages, "Tensile strength", "1.2", "MPa", 1).status == "unverified"


def test_footnote_mark_on_a_number():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 200), FILLER)
        p.insert_text((72, 300), "Tensile strength 776", fontsize=10)
        w = fitz.get_text_length("Tensile strength 776", fontsize=10)
        p.insert_text((72 + w, 296), "1", fontsize=6)
        p.insert_text((72 + w + 4, 300), " MPa", fontsize=10)
    pages = _pdf(build)
    assert _check(pages, "Tensile strength", "776", "MPa", 1).status == "ok"
    # and the glued reading is gone: 7761 is not on the page
    assert _check(pages, "Tensile strength", "7761", "MPa", 1).status == "unverified"


def test_exponent():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 200), FILLER)
        p.insert_text((72, 300), "Volume resistivity 2.5 x 10", fontsize=10)
        w = fitz.get_text_length("Volume resistivity 2.5 x 10", fontsize=10)
        p.insert_text((72 + w, 296), "15", fontsize=6)
        p.insert_text((72 + w + 8, 300), " Ohm cm", fontsize=10)
    pages = _pdf(build)
    assert "10^15" in pages[0]
    for v in ("2.5e15", "2.5 x 10^15", "2.5 × 1015"):     # the last as NFKC flattens 10¹⁵
        assert _check(pages, "Volume resistivity", v, "Ohm cm", 1).status == "ok", v


def test_en_dash_range():
    def build(doc):
        p = doc.new_page()
        _box(p, (40, 40, 560, 800), FILLER + "The glass transition was found at 143–147 °C.")
    pages = _pdf(build)
    for v in ("143-147", "143–147", "143 – 147"):
        p = _check(pages, "Glass transition temperature", v, "°C", 1)
        assert p.status == "ok", (v, p.flag_reason)
