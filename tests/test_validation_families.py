"""Fix plan phase 4 (complaints A11, A12, B7, C8): shields, new checked
families, bare-unit notes, in-document conflict notes."""

from __future__ import annotations

import pytest

import extraction as E
from extraction import Extraction, Material, Property, canonicalize, verify_against_text


def _fam(name):
    f = E._match_family(Property(section="", property_name=name, value_raw="1"))
    return f.name if f else None


def _prop(name, raw, unit="", **kw):
    p = Property(section="Mechanical", property_name=name, value_raw=raw, unit=unit, page=1, **kw)
    E._fill_numeric(p)
    return p


# --------------------------------------------------------------------------
# B7: shields — a family keyword inside another quantity's name
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "Weibull modulus", "Specific modulus", "Section modulus",
    "Areal density", "Linear density", "Crosslink density", "Cross-link density",
    "Melting enthalpy", "Crystallization enthalpy", "Heat of fusion",
    "Tensile strength retention", "Specific strength", "CAI strength retention",
    "Crystallization kinetics parameter n", "Crystallization half-time",
    "Mode-I interlaminar fracture toughness change (onset)",
    "Thermal conductivity improvement factor (FEM)", "Intrinsic viscosity",
])
def test_shielded_names_get_no_check(name):
    fam = _fam(name)
    assert fam and fam.startswith("shield_"), (name, fam)
    uc, si, problem = canonicalize(_prop(name, "12", "J/g"))
    assert problem is None and si is None


@pytest.mark.parametrize("name, fam", [
    ("Density", "density"), ("Bulk density", "density"),
    ("Melting temperature", "melting"), ("Crystallization temperature", "crystallization"),
    ("Storage modulus", "storage_modulus"), ("Tensile strength", "tensile_strength"),
])
def test_shields_do_not_swallow_the_real_families(name, fam):
    assert _fam(name) == fam


# --------------------------------------------------------------------------
# A12 / 4.3: frequent unmatched names now get a unit + range check
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, raw, unit, uc, si, problem", [
    ("Thermal conductivity", "0.25", "W/(m·K)", "W/(m·K)", 0.25, None),
    ("Thermal conductivity", "0.25", "W m-1 K-1", "W/(m·K)", 0.25, None),
    ("Thermal conductivity", "250", "mW/mK", "W/(m·K)", 0.25, None),
    ("Thermal conductivity", "0.25", "MPa", "W/(m·K)", None, "unit_review:unexpected_unit"),
    ("Fiber volume fraction", "55", "%", "%", 0.55, None),
    ("Fibre volume fraction", "0.55", "", "%", 0.55, None),        # bare fraction
    ("Fiber volume fraction", "55", "wt%", "%", None, "unit_review:unexpected_unit"),
    ("Void content", "1.2", "%", "%", 0.012, None),
    ("Void content", "1.2", "", "%", None, "unit_review:unexpected_unit"),  # 1.2 % or 120 %?
    ("Degree of crystallinity", "35", "%", "%", 0.35, None),
    ("Poisson's ratio", "0.32", "", "", 0.32, None),
    ("Coefficient of friction", "0.4", "", "", 0.4, None),
    ("Viscosity", "350", "Pa·s", "Pa·s", 350.0, None),
    ("Melt viscosity", "350", "Pa s", "Pa·s", 350.0, None),
    ("Zero-shear viscosity", "4.84", "Pas", "Pa·s", 4.84, None),
    ("Viscosity", "1200", "mPa·s", "Pa·s", 1.2, None),
    ("Viscosity", "120", "cP", "Pa·s", 0.12, None),
    ("Mode I interlaminar fracture toughness", "1.2", "kJ/m2", "J/m²", 1200.0, None),
    ("GIC", "850", "J/m²", "J/m²", 850.0, None),
    ("Fracture toughness (KIC)", "3.1", "MPa·m^1/2", "MPa·m^0.5", 3.1e6, None),
    ("Fracture toughness (KIC)", "3.1", "MPa√m", "MPa·m^0.5", 3.1e6, None),
    ("Vicat softening temperature", "210", "°C", "°C", 483.15, None),
    ("Nozzle temperature", "380", "°C", "°C", 653.15, None),
])
def test_new_families(name, raw, unit, uc, si, problem):
    got_uc, got_si, got_problem = canonicalize(_prop(name, raw, unit))
    assert got_uc == uc
    if si is None:
        assert got_si is None
    else:
        assert got_si == pytest.approx(si, rel=1e-3)
    if problem is None:
        assert got_problem is None
    else:
        assert got_problem and got_problem.startswith(problem)


def test_new_family_range_check():
    assert E.plausibility_problem(_prop("Fiber volume fraction", "95", "%"))
    assert E.plausibility_problem(_prop("Poisson's ratio", "3.2", ""))
    assert E.plausibility_problem(_prop("Thermal conductivity", "25000", "W/mK"))
    assert E.plausibility_problem(_prop("Fiber volume fraction", "58", "%")) is None


def test_gic_does_not_match_magic():
    assert _fam("Magic angle") is None


def test_crystallinity_temperature_is_a_temperature():
    # was checked as a % (export row: 265 °C -> unit_review)
    assert canonicalize(_prop("Crystallinity temperature", "265", "°C"))[2] is None


def test_per_linear_density_units_are_shielded():
    # 'modulus of yarn' in cN/dtex is a specific modulus, not GPa
    for unit in ("cN dtex-1", "cN/dtex", "g/den", "gpd"):
        assert _fam_u("Modulus of yarn", unit) == "shield_per_linear_density", unit


def _fam_u(name, unit):
    f = E._match_family(Property(section="", property_name=name, value_raw="1", unit=unit))
    return f.name if f else None


@pytest.mark.parametrize("unit", ["µm m-1 K-1", "µm/m-°C", "W m-1 K-1"])
def test_spaced_inverse_units_normalize(unit):
    name = "Thermal conductivity" if unit.startswith("W") else "Coefficient of thermal expansion"
    assert canonicalize(_prop(name, "2.1", unit))[2] is None


# --------------------------------------------------------------------------
# A11 / 4.4: a unit decided by magnitude gets a soft note
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, raw, note", [
    ("Elongation at break", "0.3", "note:bare_unit_guess:elongation:x100"),
    ("Elongation at break", "2.4", "note:bare_unit_guess:elongation:x1"),
    ("CTE", "2.3e-5", "note:bare_unit_guess:cte:x1e+06"),
    ("Fiber volume fraction", "0.55", "note:bare_unit_guess:fiber_volume_fraction:x100"),
])
def test_bare_unit_note(name, raw, note):
    assert E.unit_notes(_prop(name, raw, "")) == [note]


def test_no_note_with_a_unit_or_a_dimensionless_family():
    assert E.unit_notes(_prop("Elongation at break", "2.4", "%")) == []
    assert E.unit_notes(_prop("Elongation at break", "2.4 %", "")) == []
    assert E.unit_notes(_prop("Poisson's ratio", "0.3", "")) == []


def test_bare_unit_note_reaches_flag_reason_without_changing_status():
    p = _prop("Elongation at break", "0.3", "", source_quote="elongation at break 0.3")
    verify_against_text(Extraction(materials=[Material(material_name="PA6", properties=[p])]),
                        ["The elongation at break 0.3 was measured on dog-bone specimens."])
    assert p.status == "ok"
    assert "note:bare_unit_guess:elongation:x100" in p.flag_reason


# --------------------------------------------------------------------------
# C8 / 4.5: two values for one material, property and condition
# --------------------------------------------------------------------------

PAGE = "Tensile strength 2410 MPa (sample A) and 2140 MPa (sample B); 349.5 ksi. 23 °C"


def _verify(*props, page=PAGE):
    ext = Extraction(materials=[Material(material_name="PEEK", properties=list(props))])
    verify_against_text(ext, [page])
    return props


def test_conflicting_values_get_a_note_on_both():
    a, b = _verify(_prop("Tensile strength", "2410", "MPa"), _prop("Tensile strength", "2140", "MPa"))
    assert a.status == b.status == "ok"
    assert "note:conflict_in_document:2_values" in a.flag_reason
    assert "note:conflict_in_document:2_values" in b.flag_reason


def test_same_value_in_other_units_is_no_conflict():
    a, b = _verify(_prop("Tensile strength", "2410", "MPa"), _prop("Tensile strength", "349.5", "ksi"))
    assert "conflict" not in a.flag_reason and "conflict" not in b.flag_reason


def test_different_condition_or_route_is_no_conflict():
    a, b = _verify(_prop("Tensile strength", "2410", "MPa", test_condition="23 °C"),
                   _prop("Tensile strength", "2140", "MPa", test_condition="120 °C"))
    assert "conflict" not in a.flag_reason
    a, b = _verify(_prop("Tensile strength", "2410", "MPa", process_id="P1"),
                   _prop("Tensile strength", "2140", "MPa", process_id="P2"))
    assert "conflict" not in a.flag_reason
