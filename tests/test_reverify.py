"""reverify.py (fix plan 7.1 / 7.2): the offline core — re-verifying stored
rows of one document against its page text, what is skipped, the summary."""
import extraction as E
import reverify

PAGE = ("Table 2. Mechanical properties of PEEK-CF30\n"
        "Tensile strength 2410 MPa (ISO 527)\nTensile modulus 135 GPa\n")


def _row(**kw):
    base = {"source_sha1": "s" * 40, "material_name": "PEEK-CF30", "material_key": "peek-cf30",
            "section": "Mechanical", "origin": "text", "status": "ok", "page": 1, "unit": "MPa",
            "_addr": "(0,1)"}
    base.update(kw)
    return base


def test_a_grounded_row_stays_ok_and_gets_the_new_bookkeeping():
    r = _row(property_name="Tensile strength", value_raw="2410", value_num=2410,
             source_quote="Tensile strength 2410 MPa (ISO 527)")
    (v,) = reverify.reverify_document([r], [PAGE])
    assert v["status"] == "ok"
    assert v["evidence_level"] in ("cited_page_in_quote", "cited_page")
    assert v["verifier_version"] == E.VERIFIER_VERSION
    assert v["value_si"] and abs(v["value_si"] - 2.41e9) < 1


def test_old_ok_rows_that_fail_the_new_rules_leave_ok():
    mismatch = _row(property_name="Tensile strength", value_raw="2410", value_num=2140,
                    source_quote="Tensile strength 2410 MPa (ISO 527)")
    wrong_page = _row(property_name="Tensile modulus", value_raw="135", value_num=135, unit="GPa",
                      source_quote="Tensile modulus 135 GPa", page=2)
    v1, v2 = reverify.reverify_document([mismatch, wrong_page], [PAGE, "References\n"])
    assert v1["status"] == "value_mismatch"
    assert v2["status"] != "ok" and v2["evidence_level"] == "off_page"


def test_rows_a_person_decided_figure_rows_and_rejected_rows_are_left_alone():
    assert reverify.skip_reason(_row(review_action="promote")) == "decided by a person"
    assert reverify.skip_reason(_row(origin="figure")) == "figure row"
    assert reverify.skip_reason(_row(status="rejected")) == "rejected"
    assert reverify.skip_reason(_row(source_sha1="")) == "no source_sha1"
    assert reverify.skip_reason(_row()) == ""


def test_summary_counts_ok_rows_leaving_ok():
    changes = [("Polymers", {"status": "ok"}, {"status": "ok", "evidence_level": "cited_page"}),
               ("Polymers", {"status": "ok"}, {"status": "off_page", "evidence_level": "off_page"}),
               ("Fibers", {"status": "unit_review"}, {"status": "unit_review", "evidence_level": "cited_page"})]
    s = reverify.summarize(changes, {"documents": 2})
    assert s["ok_before"] == 2 and s["ok_leaving_ok"] == 1 and s["ok_leaving_share"] == 0.5
    assert s["status_old_to_new"]["all"]["ok -> off_page"] == 1
    assert s["status_old_to_new"]["Fibers"] == {"unit_review -> unit_review": 1}
    assert s["evidence_level_new"]["cited_page"] == 2


def test_rows_are_grouped_by_material_so_conflict_notes_still_work():
    a = _row(property_name="Tensile strength", value_raw="2410", value_num=2410,
             source_quote="Tensile strength 2410 MPa (ISO 527)")
    b = _row(property_name="Tensile strength", value_raw="135", value_num=135,
             source_quote="Tensile modulus 135 GPa")
    va, vb = reverify.reverify_document([a, b], [PAGE])
    assert "conflict" in (va["flag_reason"] + vb["flag_reason"]).lower()


def test_second_reading_notes_survive_a_reverification():
    r = _row(property_name="Tensile strength", value_raw="2410", value_num=2410,
             source_quote="Tensile strength 2410 MPa (ISO 527)",
             flag_reason="old reason; second_reading:agree:gemini-x")
    (v,) = reverify.reverify_document([r], [PAGE])
    assert "second_reading:agree:gemini-x" in v["flag_reason"]
    assert "old reason" not in v["flag_reason"]


def test_two_grades_of_one_name_are_not_a_conflict():
    page = "PEEK 150G tensile strength 98 MPa\nPEEK 450G tensile strength 100 MPa\n"
    a = _row(material_name="PEEK", material_key="peek|150g", property_name="Tensile strength", value_raw="98",
             value_num=98, source_quote="PEEK 150G tensile strength 98 MPa")
    b = _row(material_name="PEEK", material_key="peek|450g", property_name="Tensile strength", value_raw="100",
             value_num=100, source_quote="PEEK 450G tensile strength 100 MPa")
    va, vb = reverify.reverify_document([a, b], [page])
    assert "conflict" not in va["flag_reason"] and "conflict" not in vb["flag_reason"]
