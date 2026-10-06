"""audit.py (fix plan 7.3 / 7.7): allocation, intervals, kappa, a full
sample -> fill in -> score round trip on synthetic rows."""
import csv
import random

import audit


def test_allocation_is_proportional_with_a_floor_and_sums_to_the_total():
    a = audit.allocate({"cited_page_in_quote": 9000, "cited_page": 800, "off_page": 150, "quote_only": 50},
                       400, 20)
    assert sum(a.values()) == 400
    assert a["quote_only"] >= 20 and a["off_page"] >= 20
    assert a["cited_page_in_quote"] > a["cited_page"] > a["off_page"]


def test_small_population_is_taken_whole():
    assert audit.allocate({"a": 5, "b": 7}, 400) == {"a": 5, "b": 7}
    assert audit.allocate({"a": 300, "b": 3}, 100, 20)["b"] == 3


def test_wilson_and_stratified_intervals():
    lo, hi = audit.wilson(90, 100)
    assert 0.82 < lo < 0.84 and 0.94 < hi < 0.96
    s = audit.stratified({"x": (95, 100), "y": (40, 50)}, {"x": 9000, "y": 1000})
    assert abs(s["precision"] - (0.9 * 0.95 + 0.1 * 0.8)) < 1e-9
    assert s["low"] < s["precision"] < s["high"]


def test_kappa():
    assert audit.kappa([(True, True)] * 8 + [(False, False)] * 2) == 1.0
    assert audit.kappa([(True, False), (False, True)] * 5) < 0
    assert audit.kappa([]) is None


def _rows():
    rows = []
    for i in range(3000):
        lvl = "cited_page_in_quote" if i % 10 else "off_page"
        rows.append({"_table": "Polymers", "_addr": f"({i},1)", "status": "ok", "evidence_level": lvl,
                     "origin": "text", "property_name": "Tg", "value_raw": str(i)})
    for i in range(300):
        rows.append({"_table": "Fibers", "_addr": f"({i},2)", "status": "unit_review", "origin": "text"})
    for i in range(50):
        rows.append({"_table": "Fibers", "_addr": f"({i},3)", "status": "figure_estimate", "origin": "figure"})
    rows.append({"_table": "Fibers", "_addr": "(0,9)", "status": "rejected", "origin": "text"})
    return rows


def test_sample_fill_score_round_trip(tmp_path):
    drawn = audit.draw(_rows(), 400, 100, 100, 20, seed=1)
    m = audit.write_sample(tmp_path, drawn, overlap=50, seed=1, figure_ids={})
    assert m["sample"] == {"ok": 400, "flagged": 100, "figure": 50} and m["overlap"] == 50
    assert m["population"]["flagged"] == {"unit_review": 300}           # rejected left out
    sheets = {}
    for name in ("reviewer_A.csv", "reviewer_B.csv"):
        with (tmp_path / name).open(encoding="utf-8-sig") as fh:
            sheets[name] = list(csv.DictReader(fh))
    a_ids = {r["sample_id"] for r in sheets["reviewer_A.csv"]}
    b_ids = {r["sample_id"] for r in sheets["reviewer_B.csv"]}
    assert len(a_ids & b_ids) == 50 and len(a_ids | b_ids) == 550
    rng = random.Random(3)
    for name, rows in sheets.items():
        for r in rows:
            if r["kind"] == "ok":
                r["verdict"] = "correct" if rng.random() < 0.9 else "wrong_property"
            elif r["kind"] == "flagged":
                r["verdict"] = "correct" if rng.random() < 0.3 else "wrong_unit"
            else:
                r["verdict"] = "correct"
        with (tmp_path / name).open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    s = audit.score(tmp_path)
    assert s["missing"] == 0 and s["judged"] == 550
    assert 0.8 < s["ok"]["overall"]["precision"] < 0.95
    assert s["ok"]["binding_share_of_errors"] == 1.0
    assert s["figure"]["overall"]["precision"] == 1.0
    assert s["kappa_overlap"] is not None and s["overlap_pairs"] == 50
    # a disagreement counts with the stricter verdict
    assert all(d["A"] != d["B"] for d in s["disagreements"])


def test_a_definite_error_beats_unsure(tmp_path):
    rows = [{"_table": "Polymers", "_addr": f"({i},1)", "status": "ok", "evidence_level": "cited_page",
             "origin": "text"} for i in range(4)]
    drawn = audit.draw(rows, 4, 0, 0, 1, seed=2)
    audit.write_sample(tmp_path, drawn, overlap=4, seed=2, figure_ids={})
    for name, verdict in (("reviewer_A.csv", "unsure"), ("reviewer_B.csv", "wrong_value")):
        p = tmp_path / name
        with p.open(encoding="utf-8-sig") as fh:
            rs = list(csv.DictReader(fh))
        for r in rs:
            r["verdict"] = verdict
        with p.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
    s = audit.score(tmp_path)
    assert s["ok"]["errors"] == {"wrong_value": 4} and s["ok"]["overall"]["precision"] == 0.0
