"""eval/gt_convert.py (7.4) and eval/robustness.py (7.5 / 7.6), offline:
the GT readers and the value locator on the real files, the ablation and
the repeat comparison with a stub model."""
import pytest
import json
from pathlib import Path

import extraction as E
from eval import gt_convert, robustness

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "GT").is_dir(), reason="private corpus not present")
def test_both_gt_formats_read_with_the_standard_library():
    for name in ("GroundTruth_srep23058.xlsx", "GroundTruth_Pub57451.csv"):
        rows = gt_convert.read_gt(ROOT / "GT" / name)
        assert rows and {"material_name", "property_name", "value", "page_no"} <= set(rows[0])


def test_every_gt_file_finds_its_pdf():
    pdfs = sorted((ROOT / "Papers").glob("*.pdf"))
    for gt in (ROOT / "GT").glob("GroundTruth_*"):
        assert gt_convert.match_pdf(gt, pdfs) is not None, gt.name


def test_locate_picks_the_page_with_the_number_next_to_the_property_words():
    pages = ["Introduction 23 °C and ISO 527-3\n", "Table 1\nGlass transition 143 °C\nDensity 1.30 g/cm3\n",
             "Results: the melt was held at 143 rpm\n"]
    hit = gt_convert.locate("143", "Glass transition temperature (Tg)", pages)
    assert hit["locate"] == "located" and hit["page"] == 2 and "Glass transition 143" in hit["quote"]
    assert gt_convert.locate("999", "Tg", pages)["locate"] == "not_found"
    assert gt_convert.locate("n/a", "Tg", pages)["locate"] == "not_numeric"
    amb = gt_convert.locate("143", "speed", pages)
    assert amb["locate"] == "ambiguous" and len(amb["candidates"]) == 2


@pytest.mark.skipif(not (ROOT / "GT").is_dir() or not list((ROOT / "Papers").glob("srep23058*.pdf")), reason="private corpus not present")
def test_converted_cases_keep_the_harness_format(tmp_path):
    pdf = next((ROOT / "Papers").glob("srep23058*.pdf"))
    case, stats = gt_convert.convert(ROOT / "GT" / "GroundTruth_srep23058.xlsx", pdf)
    assert case["pdf"].endswith(pdf.name) and case["materials"]
    p = case["materials"][0]["properties"][0]
    assert {"property_name", "aliases", "unit", "page", "quote", "locate", "page_printed"} <= set(p)
    assert stats["located"] > 0
    located = [p for m in case["materials"] for p in m["properties"] if p["locate"] == "located"]
    assert all(isinstance(p["page"], int) and p["quote"] for p in located)


def _ext(rows, status_of=lambda r: "ok"):
    mat = E.Material(material_name="PEEK", properties=[
        E.Property(section="Mechanical", property_name=n, value_raw=v, value_num=float(v), unit=u)
        for n, v, u in rows])
    for p in mat.properties:
        p.status = status_of(p)
    return E.Extraction(materials=[mat])


GOLD = {"pdf": "x.pdf", "materials": [{"material_name": "PEEK", "aliases": ["peek"], "properties": [
    {"property_name": "Tensile strength", "aliases": ["tensile strength"], "value_num": 100, "unit": "MPa",
     "tolerance_pct": 5}]}]}


def test_ablation_scores_checks_off_and_on():
    ext = _ext([("Tensile strength", "100", "MPa"), ("Tensile modulus", "3", "GPa")],
               status_of=lambda p: "ok" if p.property_name == "Tensile strength" else "unverified")
    r = robustness.ablate_one(GOLD, ext)
    assert r["rows_off"] == 2 and r["rows_on"] == 1
    assert r["on"]["prop_precision"] > r["off"]["prop_precision"]
    assert r["on"]["prop_recall"] == r["off"]["prop_recall"] == 1.0


def test_repeat_counts_rows_that_come_and_go():
    a = _ext([("Tensile strength", "100", "MPa"), ("Tg", "143", "C")])
    b = _ext([("Tensile strength", "100", "MPa"), ("Tm", "343", "C")])
    c = robustness.compare_runs([a, b])
    assert c["rows_in_every_run"] == 1 and c["rows_in_some_runs"] == 2
    assert abs(c["jaccard_mean"] - 1 / 3) < 1e-3


@pytest.mark.skipif(not list((ROOT / "eval" / "gold").glob("tc910*.pdf")), reason="private corpus not present")
def test_cached_ablation_needs_no_call(tmp_path, monkeypatch):
    pdf = next((ROOT / "eval" / "gold").glob("tc910*.pdf"))
    gold = json.loads((ROOT / "eval" / "gold" / "tc910_pa6.json").read_text(encoding="utf-8"))
    gdir = tmp_path / "gold"
    gdir.mkdir()
    (gdir / pdf.name).write_bytes(pdf.read_bytes())
    (gdir / "tc910_pa6.json").write_text(json.dumps(gold))
    monkeypatch.setattr(robustness, "LAST_RUN", tmp_path / "last_run")
    stub = lambda b, f, k: _ext([("Tensile strength", "2068", "MPa")])            # noqa: E731
    live = robustness.ablation(gdir, cached=False, extract=stub)
    again = robustness.ablation(gdir, cached=True,
                                extract=lambda *a: (_ for _ in ()).throw(AssertionError("called")))
    assert live["cases"] and again["cases"] and again["cases"][0]["rows_off"] == 1
