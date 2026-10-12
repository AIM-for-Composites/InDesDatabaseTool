"""second_reading.py (fix plan 6.12): which rows qualify, how a reading is
compared, the prompt, reply parsing, and the gold measurement with a stub."""
import pytest
import json
from pathlib import Path

import extraction as E
import second_reading as SR
from eval import robustness

ROOT = Path(__file__).resolve().parent.parent


def _row(**kw):
    base = {"origin": "text", "status": "ok", "evidence_level": "cited_page_in_quote", "page": 2,
            "source_quote": "The tensile strength was 98.5 MPa", "flag_reason": "", "property_name": "Tensile strength",
            "material_name": "PEEK", "value_raw": "98.5", "unit": "MPa", "test_condition": "23 °C"}
    base.update(kw)
    return base


def test_only_weak_rows_qualify():
    assert not SR.is_weak(_row())
    assert SR.is_weak(_row(evidence_level="off_page", status="off_page"))
    assert SR.is_weak(_row(evidence_level="quote_only"))
    assert SR.is_weak(_row(status="short_value"))
    assert SR.is_weak(_row(source_quote="98.5"))                      # a bare table cell
    assert not SR.is_weak(_row(status="short_value", origin="figure"))
    assert not SR.is_weak(_row(status="short_value", review_action="promote"))
    assert not SR.is_weak(_row(status="short_value", flag_reason="x; second_reading:agree:m"))
    assert not SR.is_weak(_row(status="short_value", page=None))


def test_compare():
    assert SR.compare(_row(), {"found": True, "value_raw": "98.5", "unit": "MPa"}) == "agree"
    assert SR.compare(_row(), {"found": True, "value_raw": "98.50", "unit": ""}) == "agree"
    assert SR.compare(_row(), {"found": True, "value_raw": "89.5", "unit": "MPa"}) == "disagree"
    assert SR.compare(_row(), {"found": True, "value_raw": "98.5", "unit": "GPa"}) == "disagree"
    assert SR.compare(_row(), {"found": False}) == "not_found"
    assert SR.compare(_row(value_raw="90-100"), {"found": True, "value_raw": "90–100", "unit": "MPa"}) == "agree"


def test_prompt_and_reply():
    p = SR.prompt("PAGE", _row())
    assert "Tensile strength" in p and "PEEK" in p and "23 °C" in p and p.endswith("PAGE")
    reply = {"candidates": [{"content": {"parts": [{"text": json.dumps({"found": True, "value_raw": "1"})}]}}]}
    assert SR.parse_reply(reply)["found"] is True
    assert SR.parse_reply({"candidates": []})["found"] is False


def test_notes():
    assert SR.note("agree", "m", {}) == "second_reading:agree:m"
    assert SR.note("disagree", "m", {"value_raw": "89.5", "unit": "MPa"}) == "second_reading:disagree:m:89.5 MPa"


@pytest.mark.skipif(not list((ROOT / "eval" / "gold").glob("tc910*.pdf")), reason="private corpus not present")
def test_gold_measurement_with_a_stub_model(tmp_path):
    pdf = next((ROOT / "eval" / "gold").glob("tc910*.pdf"))
    gold = json.loads((ROOT / "eval" / "gold" / "tc910_pa6.json").read_text(encoding="utf-8"))
    gdir = tmp_path / "g"
    gdir.mkdir()
    (gdir / pdf.name).write_bytes(pdf.read_bytes())
    (gdir / "c.json").write_text(json.dumps(gold))
    mname = gold["materials"][0]["material_name"]
    weak = [E.Property(section="Mechanical", property_name="Tensile Strength", value_raw="2068", value_num=2068,
                       unit="MPa", source_quote="2068", page=2),
            E.Property(section="Mechanical", property_name="Tensile Modulus", value_raw="9.9", value_num=9.9,
                       unit="GPa", source_quote="9.9", page=2)]
    stub_extract = lambda b, f, k: E.Extraction(materials=[E.Material(material_name=mname, properties=weak)])  # noqa

    class Resp:
        def __init__(self, d):
            self.d = d

        def json(self):
            return self.d

    def stub_request(url, payload):
        text = payload["contents"][0]["parts"][0]["text"]
        val = "2068" if "Tensile Strength" in text else "99.9"
        return Resp({"candidates": [{"content": {"parts": [{"text": json.dumps(
            {"found": True, "value_raw": val, "unit": "MPa" if val == "2068" else "GPa"})}]}}],
            "usageMetadata": {"promptTokenCount": 1500, "candidatesTokenCount": 20}})

    out = robustness.second_reading_eval(gdir, "m", "k", extract=stub_extract, request=stub_request)
    assert out["weak_rows"] == 2
    assert out["agree"] == [1, 0, 0] and out["disagree"] == [0, 1, 0]
    assert out["agree_right_share"] == 1.0 and out["disagree_wrong_share"] == 1.0
    assert out["tokens_in"] == 3000
