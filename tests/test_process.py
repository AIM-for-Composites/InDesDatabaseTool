"""Processing route per property (prompt 2.1): parse, grounding, rows, SQLite."""
import fitz
import pytest

import batch_ingest
import extraction as E
import migrate

Q_PRESS = "Laminates were consolidated in a hot press at 385 C and 1 MPa for 20 min."
Q_AFP = "A second panel was made by laser-assisted automated tape placement at 8 m/min."
Q_MOD = "The tensile modulus of the pressed CF/PEEK laminate was 24.5 GPa."
Q_FIB = "The as-received carbon fiber has a density of 1.79 g/cm3."
PROC_COLS = ["process_type", "process_name", "process_conditions", "process_quote",
             "process_page", "process_status"]


def _prop(name, pid=None, quote=Q_MOD, value="24.5", unit="GPa"):
    d = {"section": "Mechanical", "property_name": name, "value_raw": value, "unit": unit,
         "source_quote": quote, "page": 2}
    if pid is not None:
        d["process_id"] = pid
    return d


RAW = {
    "processes": [
        {"process_id": "P1", "process_type": "Compression molding / hot press",
         "process_name": "hot press consolidation",
         "process_conditions": "385 C; 1 MPa; 20 min", "source_quote": Q_PRESS, "page": 1},
        {"process_id": "P2", "process_type": "tape placement (laser)",
         "process_name": "laser-assisted automated tape placement",
         "process_conditions": "8 m/min", "source_quote": Q_AFP, "page": 2},
        {"process_id": "P3", "process_type": "Autoclave", "process_name": "autoclave",
         "process_conditions": "400 C; 0.7 MPa", "source_quote": Q_PRESS, "page": 1},
        {"process_id": "P4", "process_type": "Injection molding", "process_name": "injection molding",
         "process_conditions": "", "source_quote": "Specimens were injection molded at 400 C.", "page": 1},
        {"process_id": "P1", "process_type": "Pultrusion", "source_quote": "dup id", "page": 1},
    ],
    "materials": [
        {"material_name": "Carbon fiber reinforced PEEK", "material_abbreviation": "CF/PEEK",
         "material_class": "Composite", "matrix": "PEEK", "fiber": "Carbon",
         "properties": [_prop("Tensile modulus", "P1"), _prop("Flexural modulus", "P2"),
                        _prop("Compressive modulus", "P3"), _prop("Shear modulus", "P4"),
                        _prop("Bulk modulus", "P9")]},
        {"material_name": "Carbon fiber", "material_abbreviation": "CF", "material_class": "Fiber",
         "properties": [_prop("Density", None, Q_FIB, "1.79", "g/cm3")]},
    ],
}


@pytest.fixture(scope="module")
def pages():
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 130), Q_PRESS)
    p1.insert_text((72, 150), Q_AFP)
    p2 = doc.new_page()
    p2.insert_text((72, 100), Q_MOD)
    p2.insert_text((72, 140), Q_FIB)
    data = doc.tobytes()
    doc.close()
    return E.pdf_page_texts(data)


@pytest.fixture()
def rows(pages):
    ext = E._extraction_from_json(RAW)
    E.verify_against_text(ext, pages)
    return ext, {r.property_name: r for r in E.to_rows(ext, "paper.pdf", "sha")}


def test_schema_and_prompt():
    assert E.PROMPT_VERSION == "2.1"
    assert "processes" in E.EXTRACTION_SCHEMA["properties"]
    assert "process_id" in E._PROPERTY_SCHEMA["properties"]
    assert E.EXTRACTION_SCHEMA["required"] == ["materials"]      # routes stay optional
    assert "process_id" not in E._PROPERTY_SCHEMA["required"]
    assert "PROCESSING ROUTES" in E.EXTRACTION_PROMPT and "Do NOT guess" in E.EXTRACTION_PROMPT


@pytest.mark.parametrize("name,expected", [
    ("hot-press consolidation", "Compression molding / hot press"),
    ("woven fabric hot pressing", "Compression molding / hot press"),   # 'oven' must not fire
    ("FDM", "Additive manufacturing"),
    ("Laser-assisted ATP", "Automated fiber placement / tape laying"),
    ("vacuum bag only", "Out-of-autoclave (vacuum bag / oven)"),
    ("out-of-autoclave oven cure", "Out-of-autoclave (vacuum bag / oven)"),
    ("melt spinning", "Fiber spinning"),
    ("twin-screw extrusion", "Extrusion / compounding"),
    ("atlas method", "Other"),
])
def test_norm_process_type(name, expected):
    assert E._norm_process_type("", name) == expected


def test_parse_routes(rows):
    ext, _ = rows
    assert [r.process_id for r in ext.processes] == ["P1", "P2", "P3", "P4"]   # duplicate id dropped
    assert ext.processes[1].process_type == "Automated fiber placement / tape laying"


def test_route_grounding(rows):
    ext, _ = rows
    assert {r.process_id: r.status for r in ext.processes} == {
        "P1": "grounded", "P2": "grounded_off_page",
        "P3": "conditions_unverified", "P4": "ungrounded"}


def test_rows_carry_their_route(rows):
    _, by = rows
    r = by["Tensile modulus"]
    assert (r.process_type, r.process_name, r.process_conditions, r.process_quote,
            r.process_page, r.process_status) == (
        "Compression molding / hot press", "hot press consolidation",
        "385 C; 1 MPa; 20 min", Q_PRESS, 1, "grounded")
    assert by["Flexural modulus"].process_type == "Automated fiber placement / tape laying"
    assert (by["Bulk modulus"].process_type, by["Bulk modulus"].process_status) == ("", "")
    assert (by["Density"].process_type, by["Density"].process_page) == ("", None)


def test_route_never_changes_value_status(rows):
    _, by = rows
    assert by["Compressive modulus"].status == "ok" and by["Shear modulus"].status == "ok"


def test_pre_21_response_and_no_text(pages):
    old = E._extraction_from_json({"materials": [RAW["materials"][1]]})
    E.verify_against_text(old, pages)
    assert old.processes == [] and E.to_rows(old, "p.pdf", "s")[0].process_type == ""
    ext = E._extraction_from_json(RAW)
    E.verify_against_text(ext, [])
    assert {r.status for r in ext.processes} == {"unchecked"}


def test_sqlite_columns_and_insert(rows, tmp_path):
    _, by = rows
    cols = [c for c, _ in migrate.EXTRA_COLUMNS]
    i = cols.index("process_type")
    assert cols[i:i + 6] == PROC_COLS
    vals = dict(zip(batch_ingest._INSERT_COLS, batch_ingest._row_values(by["Tensile modulus"])))
    assert vals["process_type"] == "Compression molding / hot press" and vals["process_page"] == 1
    empty = dict(zip(batch_ingest._INSERT_COLS, batch_ingest._row_values(by["Density"])))
    assert all(empty[c] is None for c in PROC_COLS)
    conn = batch_ingest.init_db(tmp_path / "t.sqlite")
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(Composites_materials)")}
        assert set(PROC_COLS) <= cols
    finally:
        conn.close()
    assert {"process_type", "process_conditions", "process_status"} <= set(batch_ingest._REVIEW_COLUMNS)
