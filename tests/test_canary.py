"""Canary gate (fix plan 6.5): the comparison logic and an offline run over
the real gold PDFs with a stubbed model that answers from the gold files."""
import pytest
import copy

import extraction as E
from eval import canary


def _from_gold(gold):
    mats = []
    for gm in gold.get("materials", []):
        props = []
        for gp in gm.get("properties", []):
            v = gp.get("value_num")
            raw = str(gp.get("value_raw") or (v if v is not None else ""))
            props.append(E.Property(section="Mechanical", property_name=gp["property_name"],
                                    value_raw=raw, unit=gp.get("unit", ""), value_num=v,
                                    value_min=gp.get("value_min"), value_max=gp.get("value_max"),
                                    source_quote="", page=None))
        mats.append(E.Material(material_name=gm["material_name"], material_class="Polymer",
                               properties=props))
    return E.Extraction(materials=mats)


def _stub(pdf_bytes, filename, api_key):
    gold = next(g for g in canary.canary_cases() if g["pdf"] == filename)
    return _from_gold(gold)


@pytest.mark.skipif(not canary.canary_cases(), reason="private corpus not present")
def test_canaries_are_the_text_gold_cases():
    cases = canary.canary_cases()
    assert len(cases) >= 4
    assert all(c.get("kind") != "figure" for c in cases)


@pytest.mark.skipif(not canary.canary_cases(), reason="private corpus not present")
def test_offline_run_scores_every_canary():
    out = canary.run("no-key", extract=_stub)
    assert len(out["cases"]) == len(canary.canary_cases())
    assert out["mean"]["prop_recall"] > 0.9            # the stub answers from the gold file
    assert set(out["mean"]) == set(canary.METRICS)
    assert all(0.0 <= c["ok_share"] <= 1.0 and c["rows"] > 0 for c in out["cases"])


def _result(recall, acc, ok, cases=None):
    cases = cases or [{"pdf": "a.pdf", "prop_recall": recall, "value_accuracy": acc, "ok_share": ok, "rows": 10}]
    return {"cases": cases, "mean": {"prop_recall": recall, "value_accuracy": acc, "ok_share": ok},
            "model": "m", "prompt_version": "2.1", "verifier_version": "v1"}


def test_inside_the_margins_passes():
    ok, lines = canary.compare(_result(0.80, 0.90, 0.70), _result(0.82, 0.91, 0.75), 0.05)
    assert ok, lines


def test_recall_drop_fails():
    ok, lines = canary.compare(_result(0.70, 0.90, 0.75), _result(0.80, 0.90, 0.75), 0.05)
    assert not ok and any("FAIL mean prop_recall" in x for x in lines)


def test_ok_share_jump_up_fails_too():
    # a check that stopped flagging looks like an improvement
    ok, lines = canary.compare(_result(0.80, 0.90, 0.95), _result(0.80, 0.90, 0.75), 0.05)
    assert not ok and any("FAIL mean ok_share" in x for x in lines)


def test_one_case_collapsing_fails_even_if_the_mean_holds():
    exp = _result(0.8, 0.9, 0.7, cases=[
        {"pdf": "a.pdf", "prop_recall": 0.8, "value_accuracy": 0.9, "ok_share": 0.7, "rows": 10},
        {"pdf": "b.pdf", "prop_recall": 0.8, "value_accuracy": 0.9, "ok_share": 0.7, "rows": 10}])
    cur = copy.deepcopy(exp)
    cur["cases"][1]["prop_recall"] = 0.5
    ok, lines = canary.compare(cur, exp, 0.1)          # mean unchanged; per-case limit 2 x 0.1
    assert not ok and any("b.pdf" in x for x in lines)


def test_a_missing_canary_fails_and_a_new_one_is_noted():
    exp = _result(0.8, 0.9, 0.7)
    cur = _result(0.8, 0.9, 0.7, cases=[{"pdf": "new.pdf", "prop_recall": 0.8, "value_accuracy": 0.9,
                                         "ok_share": 0.7, "rows": 3}])
    ok, lines = canary.compare(cur, exp)
    assert not ok and any("a.pdf" in x and "did not run" in x for x in lines)
    assert any("new.pdf" in x and "note" in x for x in lines)


def test_without_a_key_it_says_so(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert canary.main(expected_path=tmp_path / "x.json") == 2
