"""Row history (fix plan 6.14) on SQLite: a review decision copies the row's
previous values into row_history first; without the table nothing changes."""
import csv
import json
from pathlib import Path

import batch_ingest as bi
import extraction as E
import migrate


def _row(**kw):
    base = dict(material_name="PEEK", material_abbreviation="PEEK", material_key="peek",
                material_class="Polymer", section="Physical", property_name="Density", value="1.30",
                unit="g/cm3", english="", test_condition="", comments="", value_raw="1.30", value_num=1.30,
                source_pdf="ds.pdf", source_sha1="sha_A", page=1, source_quote="Density 1.30 g/cm3",
                status="unverified", flag_reason="value_not_in_pdf_text")
    base.update(kw)
    return E.PropertyRow(**base)


def _review(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _db(tmp_path):
    return bi.init_db(tmp_path / "t.sqlite")


def test_a_decision_records_the_previous_values(tmp_path):
    db = _db(tmp_path)
    migrate.ensure_history_table(db)
    bi.insert_row(db, "Polymers", _row())
    p = tmp_path / "r.csv"
    _review(p, [dict(table_name="Polymers", source_sha1="sha_A", material_key="peek", section="Physical",
                     property_name="Density", test_condition="", value_raw="1.30", review_action="reject",
                     reviewed_by="ana")])
    assert bi.promote_review_queue(db, p) == 1
    (kind, by, old, grain), = db.execute(
        "SELECT change_kind, changed_by, old_values, source_sha1 || '|' || property_name FROM row_history"
    ).fetchall()
    old = json.loads(old)
    assert kind == "reject" and by == "ana" and grain == "sha_A|Density"
    assert old["status"] == "unverified" and old["flag_reason"] == "value_not_in_pdf_text"
    assert old["review_action"] is None
    assert db.execute("SELECT status FROM Polymers").fetchone()[0] == "rejected"


def test_without_the_table_decisions_still_apply(tmp_path):
    db = _db(tmp_path)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='row_history'").fetchone():
        db.execute("DROP TABLE row_history")
    bi.insert_row(db, "Polymers", _row())
    p = tmp_path / "r.csv"
    _review(p, [dict(table_name="Polymers", source_sha1="sha_A", material_key="peek", section="Physical",
                     property_name="Density", test_condition="", value_raw="1.30", review_action="promote")])
    assert bi.promote_review_queue(db, p) == 1


def test_migrate_creates_the_history_table(tmp_path):
    db = _db(tmp_path)
    created = migrate.ensure_history_table(db)
    assert migrate.ensure_history_table(db) is False
    cols = {r[1] for r in db.execute("PRAGMA table_info(row_history)")}
    assert {"changed_at", "table_name", "source_sha1", "change_kind", "old_values", "undone_at"} <= cols
    assert created in (True, False)


def test_undo_keeps_the_earliest_change_of_each_row():
    import undo_changes
    ch = [{"id": 1, "table_name": "Polymers", "source_sha1": "a", "material_key": "k", "property_name": "Tg",
           "test_condition": "", "value_raw": "143", "origin": "text", "old_values": {"status": "ok"}},
          {"id": 2, "table_name": "Polymers", "source_sha1": "a", "material_key": "k", "property_name": "Tg",
           "test_condition": "", "value_raw": "143", "origin": "text", "old_values": {"status": "off_page"}},
          {"id": 3, "table_name": "Fibers", "source_sha1": "a", "material_key": "k", "property_name": "Tg",
           "test_condition": "", "value_raw": "143", "origin": "text", "old_values": {"status": "ok"}}]
    keep = undo_changes.earliest_per_row(ch)
    assert [c["id"] for c in keep] == [1, 3]
