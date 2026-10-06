"""Fix plan phase 2 (complaints C1, C2, C3): verifier_version + evidence_level
on every row, and a review trail with promote by row id."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import batch_ingest as bi
import extraction as E


@pytest.fixture
def db(tmp_path):
    return bi.init_db(tmp_path / "m.sqlite")


def _verified_rows(page_text: str, **kw) -> list[E.PropertyRow]:
    base = dict(section="Mechanical", property_name="Tensile strength", value_raw="2410",
                unit="MPa", page=1, value_num=2410.0)
    base.update(kw)
    ext = E.Extraction(materials=[E.Material(material_name="PEEK", material_class="Polymer",
                                             properties=[E.Property(**base)])])
    E.verify_against_text(ext, [page_text] if page_text is not None else [])
    return E.to_rows(ext, "a.pdf", "s" * 40)


# --------------------------------------------------------------------------
# C1 / C2: stamped on the row and in the DB
# --------------------------------------------------------------------------

@pytest.mark.parametrize("page_text, kw, level, status", [
    ("tensile strength 2410 MPa", {}, "cited_page", "ok"),
    ("nothing here", {}, "none", "unverified"),
    (None, {}, "unchecked", "unchecked"),
    ("tensile strength 2410 MPa", {"page": 5}, "off_page", "off_page"),
    ("x", {"value_raw": "n/a", "value_num": None}, "none", "empty_value"),
])
def test_evidence_level_and_version_on_rows(page_text, kw, level, status):
    row, = _verified_rows(page_text, **kw)
    assert (row.evidence_level, row.status) == (level, status)
    assert row.verifier_version == E.VERIFIER_VERSION


def test_columns_reach_sqlite(db):
    row, = _verified_rows("tensile strength 2410 MPa")
    bi.insert_row(db, "Polymers", row)
    got = db.execute("SELECT evidence_level, verifier_version, reviewed_by, review_action "
                     "FROM Polymers").fetchone()
    assert got == ("cited_page", E.VERIFIER_VERSION, None, None)


# --------------------------------------------------------------------------
# C3: review CSV carries id + sha1; promote by id with a trail
# --------------------------------------------------------------------------

def _flagged(db, n=1, **kw) -> list[int]:
    ids = []
    for i in range(n):
        row, = _verified_rows("nothing here", **kw)
        row.test_condition = f"cond {i}"
        bi.insert_row(db, "Polymers", row)
        ids.append(db.execute("SELECT max(id) FROM Polymers").fetchone()[0])
    db.commit()
    return ids


def _queue(db, tmp_path) -> list[dict]:
    path = tmp_path / "q.csv"
    bi.export_review_queue(db, path)
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _apply(db, tmp_path, rows: list[dict], reviewer="mathias") -> int:
    path = tmp_path / "reviewed.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=bi._REVIEW_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in bi._REVIEW_COLUMNS})
    return bi.promote_review_queue(db, path, reviewer=reviewer)


def test_queue_has_id_and_sha1(db, tmp_path):
    rid, = _flagged(db)
    q, = _queue(db, tmp_path)
    assert q["id"] == str(rid) and q["source_sha1"] == "s" * 40
    assert q["evidence_level"] == "none" and q["verifier_version"] == E.VERIFIER_VERSION


def test_promote_by_id_keeps_reason_and_stamps_trail(db, tmp_path):
    a, b = _flagged(db, 2)
    q = [r for r in _queue(db, tmp_path) if r["id"] == str(a)]
    assert _apply(db, tmp_path, q, reviewer="tejaswi") == 1
    got = db.execute("SELECT status, flag_reason, review_action, reviewed_by, reviewed_at "
                     "FROM Polymers WHERE id=?", (a,)).fetchone()
    assert got[:4] == ("ok", "value_not_in_pdf_text", "promote", "tejaswi") and got[4]
    # the sibling with the same value/property (other condition) is untouched
    assert db.execute("SELECT status FROM Polymers WHERE id=?", (b,)).fetchone() == ("unverified",)
    # idempotent: an ok row is not reviewed again
    assert _apply(db, tmp_path, q) == 0


def test_corrected_value_matches_and_is_rechecked(db, tmp_path):
    # was: --promote matched on value_raw, so a corrected value matched nothing
    rid, = _flagged(db)
    q, = _queue(db, tmp_path)
    q.update(value_raw="EDITED BY REVIEWER", value_corrected="2,140", reviewed_by="pal")
    assert _apply(db, tmp_path, [q]) == 1
    got = db.execute("SELECT status, value_raw, value, value_corrected, value_num, value_si, "
                     "review_action, reviewed_by FROM Polymers WHERE id=?", (rid,)).fetchone()
    assert got == ("ok", "2410", "2,140", "2,140", 2140.0, pytest.approx(2.14e9), "correct", "pal")


def test_correction_that_fails_the_checks_is_not_promoted(db, tmp_path):
    rid, = _flagged(db)
    q, = _queue(db, tmp_path)
    q["value_corrected"] = "2410000000"            # 2.41e9 MPa: out of range
    assert _apply(db, tmp_path, [q]) == 1
    status, reason, action = db.execute("SELECT status, flag_reason, review_action FROM Polymers "
                                        "WHERE id=?", (rid,)).fetchone()
    assert status == "unverified" and action == "correct_rejected"
    assert reason.startswith("value_not_in_pdf_text; correction_failed:out_of_range")


def test_reject_leaves_ok_and_queue(db, tmp_path):
    rid, = _flagged(db)
    q, = _queue(db, tmp_path)
    q["review_action"] = "reject"
    assert _apply(db, tmp_path, [q]) == 1
    assert db.execute("SELECT status, review_action FROM Polymers WHERE id=?",
                      (rid,)).fetchone() == ("rejected", "reject")
    assert _queue(db, tmp_path) == []


def test_unknown_action_is_skipped(db, tmp_path):
    _flagged(db)
    q, = _queue(db, tmp_path)
    q["review_action"] = "approve!!"
    assert _apply(db, tmp_path, [q]) == 0


def test_legacy_csv_matches_on_sha1_not_file_name(db, tmp_path):
    a, = _flagged(db)
    # same file name, different PDF: must not be promoted by a sha1-carrying row
    other, = _verified_rows("nothing here")
    other.source_sha1 = "t" * 40
    bi.insert_row(db, "Polymers", other)
    db.commit()
    legacy = {"table_name": "Polymers", "source_pdf": "a.pdf", "source_sha1": "s" * 40,
              "material_key": "peek", "section": "Mechanical",
              "property_name": "Tensile strength", "test_condition": "cond 0",
              "value_raw": "2410", "origin": "text"}
    path = tmp_path / "legacy.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(legacy))
        w.writeheader()
        w.writerow(legacy)
    assert bi.promote_review_queue(db, path, reviewer="m") == 1
    assert db.execute("SELECT count(*) FROM Polymers WHERE status='ok'").fetchone() == (1,)
