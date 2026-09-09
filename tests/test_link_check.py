"""Offline units for the eval --link-check helpers (figure-linkage recall):
value anchoring must use extraction._grounded's digit boundaries, and the
hit / false-link lenses must agree about what a link points at."""
from __future__ import annotations

from types import SimpleNamespace

from eval.__main__ import _link_ref_num, _link_value_sentence, _score_linked_rows
from extraction import PropertyRow


def test_value_sentence_digit_boundaries_and_form_order():
    pages = ["Filler. The modulus was 58.0 GPa here. Bearing 58.9 Msi elsewhere."]
    page, sent = _link_value_sentence(pages, {"value_num": 58.0})
    assert page == 1 and "58.0 GPa" in sent and "Bearing" not in sent
    # '585' must not anchor inside '585.2'
    assert _link_value_sentence(["It was 585.2 MPa."], {"value_num": 585}) == (None, None)
    # unsigned '18' must not anchor inside '-18.0'
    assert _link_value_sentence(["Tg of -18.0 C was seen."], {"value_num": 18}) == (None, None)
    # '200' must not anchor inside '1,200'
    assert _link_value_sentence(["A load of 1,200 N was applied."], {"value_num": 200}) == (None, None)
    # a range anchors on its lo-hi token
    page, sent = _link_value_sentence(["Tg (glass transition) 70-75C always."],
                                      {"value_min": 70, "value_max": 75})
    assert page == 1 and "70-75" in sent


def test_value_sentence_trims_to_the_sentence():
    pages = ["Results are given in Fig. 9. The strength was 610 MPa. More prose follows."]
    page, sent = _link_value_sentence(pages, {"value_num": 610})
    # the neighbouring citation stays OUT of the stub quote — the metric must
    # measure the linker's context scan, not a generous window
    assert page == 1 and sent == "The strength was 610 MPa." and "Fig. 9" not in sent


def _stub_row(figure_id="", figure_ref=""):
    r = PropertyRow(material_name="M", material_abbreviation="", material_key="",
                    material_class="", section="", property_name="P", value="",
                    unit="", english="", test_condition="", comments="", value_raw="",
                    page=1, source_quote="q")
    r.figure_id, r.figure_ref = figure_id, figure_ref
    return r


def test_score_linked_rows_lenses_agree():
    figs_by_id = {"f6": SimpleNamespace(caption="Figure 6. tensile results"),
                  "f2": SimpleNamespace(caption="Figure 2. setup"),
                  "fx": SimpleNamespace(caption="")}
    lab = lambda ref: ({}, {"figure_ref": ref}, 1, "q")
    labeled = [lab("Fig. 6"),   # linked right, ref carried on the row
               lab("Fig. 6"),   # linked right, empty row ref -> caption number decides
               lab("Fig. 6"),   # linked to the WRONG figure -> miss
               lab("Fig. 6"),   # unlinked -> miss
               lab(""),         # uncited but linked to an UNCAPTIONED figure -> false link
               lab("")]         # uncited, unlinked
    rows = [_stub_row("f6", "Fig. 6"),
            _stub_row("f6", ""),
            _stub_row("f2", "Fig. 2"),
            _stub_row(),
            _stub_row("fx", ""),
            _stub_row()]
    assert _score_linked_rows(rows, labeled, figs_by_id) == (2, 2, 1)


def test_ref_num_reads_numbers_not_letters():
    assert _link_ref_num("Fig. 6") == 6
    assert _link_ref_num("Fig. 6(b)") == 6
    assert _link_ref_num("") is None
    assert _link_ref_num("Plot 3") is None
