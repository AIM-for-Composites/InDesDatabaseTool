"""Fix plan 6.7: the planted-error check as an offline test with floors.

paper/differentiation_20261006/planted_errors.py measures the same thing on
the real export (needs the PDFs and pandas). This version runs on a fixed
synthetic document, so a change that weakens verify_against_text fails the
build. Floors are the plan's acceptance numbers; on this fixture the current
rules catch every planted error, so a drop below a floor is a regression.
"""

from __future__ import annotations

import copy

import pytest

import extraction as E

PAGES = [
    # 1: prose, methods
    "Materials and methods. Carbon fibre reinforced PEEK laminates (APC-2, 61 % fibre "
    "volume) were consolidated in a hot press at 385 °C and 1.5 MPa for 20 min. Specimens "
    "were tested per ASTM D3039 at 23 °C and 50 % RH. Five specimens per series were used.",
    # 2: results prose
    "Results. The tensile strength of the unidirectional laminate was 2410 MPa and its "
    "tensile modulus 138.5 GPa. The flexural strength reached 1880 MPa, the interlaminar "
    "shear strength 105 MPa. The glass transition temperature measured by DMA was 143.2 °C "
    "and the melting temperature 343 °C. The density of the laminate was 1.601 g/cm3.",
    # 3: a table as a text layer reads it
    "Table 2. Properties of the quasi-isotropic laminate. Property Value Unit "
    "Compressive strength 1124 MPa Compressive modulus 61.7 GPa In-plane shear strength "
    "186.4 MPa Elongation at break 1.47 % Void content 0.83 % Coefficient of thermal "
    "expansion 3.65 ppm/°C",
]

GENUINE = [
    # (property, value_raw, unit, page, quote)
    ("Tensile strength", "2410", "MPa", 2, "The tensile strength of the unidirectional laminate was 2410 MPa"),
    ("Tensile modulus", "138.5", "GPa", 2, "its tensile modulus 138.5 GPa"),
    ("Flexural strength", "1880", "MPa", 2, "The flexural strength reached 1880 MPa"),
    ("Interlaminar shear strength", "105", "MPa", 2, "the interlaminar shear strength 105 MPa"),
    ("Glass transition temperature", "143.2", "°C", 2,
     "The glass transition temperature measured by DMA was 143.2 °C"),
    ("Melting temperature", "343", "°C", 2, "the melting temperature 343 °C"),
    ("Density", "1.601", "g/cm3", 2, "The density of the laminate was 1.601 g/cm3"),
    ("Compressive strength", "1124", "MPa", 3, "Compressive strength 1124 MPa"),
    ("Compressive modulus", "61.7", "GPa", 3, "Compressive modulus 61.7 GPa"),
    ("In-plane shear strength", "186.4", "MPa", 3, "In-plane shear strength 186.4 MPa"),
    ("Elongation at break", "1.47", "%", 3, "Elongation at break 1.47 %"),
    ("Void content", "0.83", "%", 3, "Void content 0.83 %"),
    ("Coefficient of thermal expansion", "3.65", "ppm/°C", 3,
     "Coefficient of thermal expansion 3.65 ppm/°C"),
    ("Consolidation temperature", "385", "°C", 1, "consolidated in a hot press at 385 °C"),
]


def _prop(name, value_raw, unit, page, quote) -> E.Property:
    p = E.Property(section="Mechanical", property_name=name, value_raw=value_raw, unit=unit,
                   page=page, source_quote=quote)
    E._fill_numeric(p)
    return p


def _verify(props: list[E.Property]) -> list[E.Property]:
    ext = E.Extraction(materials=[E.Material(material_name=f"m{i}", properties=[p])
                                  for i, p in enumerate(props)])
    E.verify_against_text(ext, PAGES)
    return props


# --- mutations (same as planted_errors.py; value_num follows the new string,
#     as the model would print and return the same wrong number) -------------

def _with_value(row, new):
    name, v, unit, page, quote = row
    return None if new == v else (name, new, unit, page, quote)


def transpose(row):
    v = row[1]
    d = [i for i, c in enumerate(v) if c.isdigit()]
    for a, b in zip(d, d[1:]):
        if v[a] != v[b]:
            n = list(v)
            n[a], n[b] = n[b], n[a]
            return _with_value(row, "".join(n))
    return None


def decimal_shift(row):
    v = row[1]
    if "." in v:
        a, b = v.split(".")
        n = a + b[0] + ("." + b[1:] if len(b) > 1 else "")
    else:
        n = v + "0"
    return _with_value(row, n)


def last_digit(row):
    v = row[1]
    c = int(v[-1])
    return _with_value(row, v[:-1] + str(c - 1 if c == 9 else c + 1))


def wrong_page(row):
    name, v, unit, page, quote = row
    return (name, v, unit, 1 if page != 1 else 2, quote)


def invented_quote(row):
    name, v, unit, page, _ = row
    return (name, v, unit, page,
            f"The value determined for this specimen series was {v} {unit} under the stated conditions.")


def _rate(mutate, caught) -> tuple[int, int]:
    muts = [m for m in (mutate(r) for r in GENUINE) if m is not None]
    props = _verify([_prop(*m) for m in muts])
    return sum(caught(p) for p in props), len(props)


def test_genuine_rows_are_accepted():
    props = _verify([_prop(*r) for r in GENUINE])
    ok = [p for p in props if p.status == "ok"]
    assert len(ok) / len(props) >= 0.95, [(p.property_name, p.status, p.flag_reason) for p in props]
    strict = [p for p in props if p.evidence_level == "cited_page_in_quote"]
    assert len(strict) / len(props) >= 0.92


@pytest.mark.parametrize("mutate, floor", [
    (transpose, 0.90), (decimal_shift, 0.90), (last_digit, 0.90),
])
def test_digit_errors_beside_an_intact_quote_are_caught(mutate, floor):
    caught, total = _rate(mutate, lambda p: p.status != "ok")
    assert total >= 10 and caught / total >= floor, (caught, total)


def test_right_value_on_wrong_page_is_caught():
    caught, total = _rate(wrong_page, lambda p: p.status != "ok")
    assert caught == total


def test_invented_quote_loses_the_strict_level():
    # the value is still on the page (status may stay ok), but the evidence
    # level must say the quote does not hold it
    caught, total = _rate(invented_quote, lambda p: p.evidence_level != "cited_page_in_quote")
    assert caught == total


def test_mutation_does_not_change_the_fixture():
    before = copy.deepcopy(GENUINE)
    _rate(transpose, lambda p: True)
    assert GENUINE == before
