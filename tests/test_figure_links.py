"""Figure-linking phase: citation parsing (ported from the InDeS mapper5 with
its separator bug fixed), row->figure linking, image refs, schema, and the
batch_ingest --link-figures path incl. backfill on already-ingested PDFs."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
from pathlib import Path

import pytest

fitz = pytest.importorskip("fitz")

import batch_ingest as bi
import extraction as E
import figure_links as L
import figures as F
import migrate
import pg_mirror
from extraction import PropertyRow

from test_figures import FakeGemini, MINING_JSON, _synthetic_pdf


# ---------------------------------------------------------------------------
# parse_figure_refs / caption_figure_number
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("as shown in Fig. 3", [(3, None)]),
    ("Figure 3(b) confirms", [(3, "b")]),
    ("Fig. 3b confirms", [(3, "b")]),
    # mapper5 regression: '^' in _FIG_SEP_RE meant only the first figure of a
    # multi-figure citation was ever linked (CODE_CLEANUP.md, mapper5.py:337)
    ("Figs. 3 and 4 show the trend", [(3, None), (4, None)]),
    ("Figs 3, 4 and 6", [(3, None), (4, None), (6, None)]),
    ("Fig. 3 & 4", [(3, None), (4, None)]),
    ("Figs. 3–5", [(3, None), (4, None), (5, None)]),          # range expanded
    ("Fig.12(a); config file; figured out", [(12, "a")]),     # no 'fig' inside words
    ("Table 2 and Fig. S3", []),                               # supplementary: not harvestable
    ("Fig. 3 and Table 2", [(3, None)]),
    ("Fig. 2 at 25 °C", [(2, None)]),
    ("", []),
])
def test_parse_figure_refs(text, expected):
    assert L.parse_figure_refs(text) == expected


def test_continuation_number_that_is_a_value_is_not_a_figure():
    assert L.parse_figure_refs("Fig. 3, 25 MPa was reached") == [(3, None)]
    assert L.parse_figure_refs("Fig. 3 to 25.4 GPa") == [(3, None)]
    assert L.parse_figure_refs("Figs. 3 and 60 %") == [(3, None)]


def test_known_numbers_gate_continuations_but_not_the_first():
    # 25 is not a figure this PDF has -> dropped
    # ... and the walk stops there: what follows a non-figure number is prose
    assert L.parse_figure_refs("Fig. 3, 25 and 4", known_numbers={1, 2, 3, 4}) == [(3, None)]
    # first number is always kept so the caller can count "cited but not harvested"
    assert L.parse_figure_refs("Fig. 9", known_numbers={1, 2}) == [(9, None)]


def test_sanity_cap_applies_when_figure_numbers_are_unknown():
    # no harvested captions to check against: an absurd first number is noise,
    # not a citation of a figure the harvest missed
    assert L.parse_figure_refs("see Fig. 999") == []
    # a PDF that really announces figure 999 keeps the citation
    assert L.parse_figure_refs("see Fig. 999", known_numbers={999}) == [(999, None)]


def test_caption_number_is_anchored_to_the_label():
    assert L.caption_figure_number("Fig. 3. Stress-strain curves") == 3
    assert L.caption_figure_number("Figure 12: modulus") == 12
    assert L.caption_figure_number("FIG. 7 DMA traces") == 7
    assert L.caption_figure_number("Data replotted from Fig. 5 of ref. 12") is None
    assert L.caption_figure_number("") is None


# ---------------------------------------------------------------------------
# link_rows_to_figures on stub objects
# ---------------------------------------------------------------------------

def _fig(fid, page, caption, png=b"\x89PNG-" + b"x" * 8, bbox=(0, 0, 10, 10)):
    return F.Figure(figure_id=fid, source_pdf="p.pdf", source_sha1="s" * 40, page=page,
                    bbox=bbox, caption=caption, image_path=f"/nope/{fid}.png",
                    image_sha256="a" * 64, width_px=100, height_px=100, route="raster",
                    png_bytes=png)


def _row(quote, page=1, prop="Tensile strength", mat="PEKK composite", origin="text", **kw):
    return PropertyRow(material_name=mat, material_abbreviation="PEKK", material_key="pekk",
                       material_class="Composite", section="Mechanical", property_name=prop,
                       value="824", unit="MPa", english="", test_condition="", comments="",
                       value_raw="824", page=page, source_quote=quote, origin=origin, **kw)


def test_citation_link_scores_and_fields():
    figs = [_fig("f1", 2, "Fig. 1. Stress-strain of PEKK"), _fig("f2", 4, "Figure 2. DMA")]
    same_page = _row("Strength of 824 MPa (Fig. 2)", page=4)
    other_page = _row("see Fig. 1 for the curve", page=1)
    unlinked = _row("no citation here", page=2)
    st = L.link_rows_to_figures([same_page, other_page, unlinked], figs)
    assert (same_page.figure_id, same_page.figure_ref, same_page.figure_link_score) == ("f2", "Fig. 2", 0.95)
    assert same_page.figure_link_signals == "figure_citation, page_confirm"
    assert (other_page.figure_id, other_page.figure_link_score, other_page.figure_link_signals) == ("f1", 0.9, "figure_citation")
    assert unlinked.figure_id == "" and unlinked.figure_link_score is None
    assert (st.rows_seen, st.rows_linked, st.via_citation, st.via_fallback) == (3, 2, 2, 0)
    assert st.linked_figure_ids == ["f2", "f1"]
    # a link never touches the value or the status
    assert same_page.status == "ok" and same_page.value == "824"


def test_multi_citation_prefers_first_cited_then_same_page():
    figs = [_fig("f1", 2, "Fig. 1 a"), _fig("f2", 5, "Fig. 2 b"), _fig("f3", 5, "Fig. 3 c")]
    r = _row("Figs. 1 and 2 show it", page=5)
    L.link_rows_to_figures([r], figs)
    assert r.figure_id == "f2" and r.figure_link_score == 0.95     # page-confirmed beats first-cited
    r2 = _row("Figs. 1 and 2 show it", page=9)
    L.link_rows_to_figures([r2], figs)
    assert r2.figure_id == "f1"                                    # tie on score -> first cited


def test_panel_letter_picks_the_raster_in_reading_order():
    # three rasters share the "Figure 3" caption: (a)/(b) side by side on the
    # top row, (c) below — reading order maps a, b, c regardless of harvest order
    cap = "Figure 3. Stress-strain of (a) PPS, (b) PEKK, (c) PEEK"
    f_a = _fig("fa", 2, cap, bbox=(72, 100, 260, 240))
    f_b = _fig("fb", 2, cap, bbox=(300, 105, 490, 240))     # same row: y within a band
    f_c = _fig("fc", 2, cap, bbox=(72, 300, 260, 440))
    harvested = [f_c, f_b, f_a]                             # scrambled on purpose
    r = _row("see Fig. 3(b)", page=2)
    L.link_rows_to_figures([r], harvested)
    assert (r.figure_id, r.figure_ref) == ("fb", "Fig. 3(b)")
    assert r.figure_link_signals == "figure_citation, panel_order, page_confirm"
    # no letter: all panels stay candidates, no panel signal
    r2 = _row("see Fig. 3", page=2)
    L.link_rows_to_figures([r2], harvested)
    assert r2.figure_id in {"fa", "fb", "fc"} and "panel_order" not in r2.figure_link_signals
    # letter beyond the harvested panels: fall back to every panel
    r3 = _row("see Fig. 3(h)", page=2)
    L.link_rows_to_figures([r3], harvested)
    assert r3.figure_id != "" and "panel_order" not in r3.figure_link_signals


def test_panel_rows_cluster_by_gap_not_grid():
    # tops 119.5 / 120.5 straddle the 120pt (3x40) grid line yet are ONE
    # visual row: (a) is the left panel even though its top is the lower one
    cap = "Figure 3. (a) left, (b) right"
    f_a = _fig("fa", 2, cap, bbox=(72, 120.5, 260, 240))
    f_b = _fig("fb", 2, cap, bbox=(300, 119.5, 490, 240))
    r = _row("see Fig. 3(a)", page=2)
    L.link_rows_to_figures([r], [f_b, f_a])
    assert r.figure_id == "fa" and "panel_order" in r.figure_link_signals


def test_panel_letter_indexes_within_one_page_only():
    # 'Figure 3 (continued)' on an earlier page joins the number-3 bucket but
    # must not shift the letter index of the real panels
    stray = _fig("fs", 1, "Figure 3. (continued)")
    f_a = _fig("fa", 2, "Figure 3. panels", bbox=(72, 100, 260, 240))
    f_b = _fig("fb", 2, "Figure 3. panels", bbox=(300, 100, 490, 240))
    r = _row("see Fig. 3(a)", page=2)
    L.link_rows_to_figures([r], [stray, f_a, f_b])
    assert r.figure_id == "fa"
    # a row far from every panel: no cross-page indexing, no panel signal
    r2 = _row("see Fig. 3(b)", page=9)
    L.link_rows_to_figures([r2], [stray, f_a, f_b])
    assert "panel_order" not in r2.figure_link_signals


def test_near_quote_citation_uses_page_text():
    figs = [_fig("f1", 2, "Fig. 1. Stress-strain")]
    r = _row("The PEKK composite (824 MPa) is stronger", page=1)
    pages = ["Intro text. The PEKK  composite (824 MPa) is stronger, as Fig. 1 shows. More text."]
    st = L.link_rows_to_figures([r], figs, pages)
    assert r.figure_id == "f1" and r.figure_link_score == 0.8
    assert r.figure_link_signals == "citation_near_quote"
    assert st.via_near_quote == 1
    # the window is around the quote, not the whole page: a citation far away does not count
    r2 = _row("The PEKK composite (824 MPa) is stronger", page=1)
    far = ["Fig. 1 is discussed here. " + "filler words " * 80 + "The PEKK composite (824 MPa) is stronger."]
    L.link_rows_to_figures([r2], figs, far)
    assert r2.figure_id == ""


def test_fallback_is_off_by_default_and_marked_when_on():
    figs = [_fig("f1", 3, "Fig. 1. Tensile strength of PEKK composite laminates")]
    r = _row("strength was 824 MPa", page=3)
    L.link_rows_to_figures([r], figs)
    assert r.figure_id == ""
    r = _row("strength was 824 MPa", page=3)
    st = L.link_rows_to_figures([r], figs, allow_fallback=True)
    assert r.figure_id == "f1" and r.figure_link_score < L.CITATION_BASE_SCORE
    assert r.figure_link_signals == "page, tokens" and st.via_fallback == 1
    # far page + weak caption overlap stays below MAP_MIN_SCORE
    r = _row("strength was 824 MPa", page=9, prop="Density", mat="PA6")
    L.link_rows_to_figures([r], figs, allow_fallback=True)
    assert r.figure_id == ""


def test_fallback_score_stays_below_the_citation_band():
    # same page + near-total caption token overlap used to reach 0.90+, which
    # the docs reserve for real citations; the clamp keeps fallback at <= 0.89
    figs = [_fig("f1", 3, "Fig. 1 Tensile strength PEKK composite laminates")]
    r = _row("strength was 824 MPa", page=3, prop="Tensile strength",
             mat="PEKK composite laminates")
    L.link_rows_to_figures([r], figs, allow_fallback=True)
    assert r.figure_id == "f1" and r.figure_link_score == 0.89
    assert r.figure_link_score < L.CITATION_BASE_SCORE
    assert r.figure_link_signals == "page, tokens"


def test_empty_token_sets_are_no_evidence():
    assert L._token_overlap("", "") == 0.0
    # public-API caller with empty prop/mat + an uncaptioned same-page figure
    # must not produce a (previously perfect-scoring) link out of nothing
    figs = [_fig("f1", 3, "")]
    r = _row("no citation", page=3, prop="", mat="")
    L.link_rows_to_figures([r], figs, allow_fallback=True)
    assert r.figure_id == "" and r.figure_link_score is None


def test_figure_rows_and_prelinked_rows_are_skipped_and_missing_is_counted():
    figs = [_fig("f1", 2, "Fig. 1 x")]
    fig_row = _row("Fig. 1", origin="figure", figure_id="f1")
    pre = _row("Fig. 1", figure_id="already")
    missing = _row("see Fig. 7")
    st = L.link_rows_to_figures([fig_row, pre, missing], figs)
    assert (fig_row.figure_id, pre.figure_id, missing.figure_id) == ("f1", "already", "")
    assert st.rows_seen == 1 and st.cited_but_missing == 1 and st.rows_linked == 0


def test_no_captioned_figures_means_no_citation_links():
    figs = [_fig("f1", 2, "")]          # harvested but uncaptioned
    r = _row("see Fig. 1")
    st = L.link_rows_to_figures([r], figs)
    assert r.figure_id == "" and st.figures_indexed == 0


# ---------------------------------------------------------------------------
# attach_images: embed + S3 (mapper5 env conventions)
# ---------------------------------------------------------------------------

def test_attach_images_embed_and_s3(monkeypatch):
    figs = [_fig("f1", 2, "Fig. 1 x", png=b"PNGBYTES"), _fig("f2", 3, "Fig. 2 y")]
    a, b, c = _row("Fig. 1"), _row("Fig. 1"), _row("nothing")
    L.link_rows_to_figures([a, b, c], figs)
    # not configured: no url, nothing embedded
    monkeypatch.setattr(L, "S3_BUCKET", "")
    assert L.attach_images([a, b, c], figs) == {}
    assert a.image_url == "" and a.image == b""
    # embed copies the PNG onto every linked row only
    L.attach_images([a, b, c], figs, embed=True)
    assert a.image == b"PNGBYTES" and b.image == b"PNGBYTES" and c.image == b""
    # S3 configured: one upload per linked figure, url on every linked row
    calls = []
    monkeypatch.setattr(L, "S3_BUCKET", "imagesstorageaims")
    monkeypatch.setattr(L, "S3_PREFIX", "plots")
    monkeypatch.setattr(L, "S3_PUBLIC", False)
    urls = L.attach_images([a, b, c], figs, uploader=lambda **kw: calls.append(kw))
    assert len(calls) == 1 and calls[0]["Key"] == "plots/" + "s" * 40 + "/f1.png"
    assert calls[0]["Body"] == b"PNGBYTES" and calls[0]["ContentType"] == "image/png"
    assert urls == {"f1": "s3://imagesstorageaims/plots/" + "s" * 40 + "/f1.png"}
    assert a.image_url == b.image_url == urls["f1"] and c.image_url == ""
    # public bucket -> https URL (Categorized_Search._s3_bytes resolves both)
    monkeypatch.setattr(L, "S3_PUBLIC", True)
    assert L.s3_url_for("k/x.png").startswith("https://imagesstorageaims.s3.")


def test_s3_upload_failure_is_swallowed(monkeypatch):
    monkeypatch.setattr(L, "S3_BUCKET", "b")
    def boom(**kw):
        raise RuntimeError("no creds")
    figs = [_fig("f1", 2, "Fig. 1 x")]
    r = _row("Fig. 1")
    L.link_rows_to_figures([r], figs)
    assert L.attach_images([r], figs, uploader=boom) == {} and r.image_url == ""


# ---------------------------------------------------------------------------
# schema + row values
# ---------------------------------------------------------------------------

def test_migrate_adds_link_columns_and_png_bytes(tmp_path):
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(str(db))
    conn.executescript(bi.SCHEMA_DDL)
    # an old-style figures table without png_bytes
    conn.executescript(migrate.FIGURES_DDL.replace(",\n    png_bytes BLOB", ""))
    conn.commit(); conn.close()
    conn = bi.init_db(db)
    for t in bi.ALL_TABLES:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({t})")}
        assert {"figure_ref", "figure_link_score", "figure_link_signals", "image_url", "image"} <= cols
    fcols = {r[1] for r in conn.execute("PRAGMA table_info(figures)")}
    assert "png_bytes" in fcols
    # idempotent
    assert migrate.ensure_columns(conn, "Polymers") == []
    assert migrate.ensure_figures_table(conn) is False


def test_pg_type_maps_blob_to_bytea():
    assert pg_mirror._pg_type("BLOB") == "bytea"
    for name, t in migrate.EXTRA_COLUMNS:
        pg_mirror._pg_type(t)      # every column type is mappable


def test_row_values_carry_link_columns_and_guard_still_applies():
    r = _row("Fig. 1", figure_id="f1", figure_ref="Fig. 1", figure_link_score=0.95,
             figure_link_signals="figure_citation, page_confirm", image_url="s3://b/k.png", image=b"PNG")
    vals = dict(zip(bi._INSERT_COLS, bi._row_values(r)))
    assert vals["figure_id"] == "f1" and vals["figure_ref"] == "Fig. 1"
    assert vals["figure_link_score"] == 0.95 and vals["image_url"] == "s3://b/k.png" and vals["image"] == b"PNG"
    assert vals["status"] == "ok"                       # a link never changes status
    empty = _row("x")
    vals = dict(zip(bi._INSERT_COLS, bi._row_values(empty)))
    assert vals["figure_ref"] is None and vals["image"] is None and vals["figure_link_score"] is None
    fig_row = _row("cap", origin="figure", figure_id="f9")
    assert dict(zip(bi._INSERT_COLS, bi._row_values(fig_row)))["status"] == "figure_estimate"


# ---------------------------------------------------------------------------
# batch_ingest --link-figures end to end (SQLite)
# ---------------------------------------------------------------------------

LINK_TEXT_JSON = {"materials": [
    {"material_name": "PPS composite", "material_abbreviation": "PPS", "material_class": "Composite",
     "trade_grade": "", "manufacturer": "", "matrix": "PPS", "fiber": "carbon", "fiber_volume_fraction": "",
     "properties": [{"section": "Mechanical", "property_name": "Tensile strength", "value_raw": "608",
                     "unit": "MPa", "source_quote": "Average tensile strength (608 MPa) of the PPS composite, see Figure 1",
                     "page": 1}]},
    {"material_name": "PEKK composite", "material_abbreviation": "PEKK", "material_class": "Composite",
     "trade_grade": "", "manufacturer": "", "matrix": "PEKK", "fiber": "carbon", "fiber_volume_fraction": "",
     "properties": [{"section": "Mechanical", "property_name": "Tensile strength", "value_raw": "824",
                     "unit": "MPa", "source_quote": "The PEKK composite (824 MPa) is stronger", "page": 1},
                    {"section": "Thermal", "property_name": "Glass transition temperature", "value_raw": "160",
                     "unit": "°C", "source_quote": "Tg of 160 °C was measured", "page": 1},
                    {"section": "Physical", "property_name": "Density", "value_raw": "1.31",
                     "unit": "g/cm3", "source_quote": "The density of 1.31 g/cm3 was constant", "page": 1}]},
]}


def _link_pdf(tmp_path: Path) -> Path:
    """The test_figures synthetic PDF (Figure 1 raster on p2, Fig. 2 vector on
    p3) with page-1 text exercising every link tier: Figure 1 cited INSIDE the
    PPS quote (0.90), Fig. 2 closing the PEKK sentence (0.80, near quote),
    Fig. 1 in the sentence AFTER the Tg quote (0.70), and a density sentence
    that cites nothing (unlinked)."""
    base = _synthetic_pdf(tmp_path)
    doc = fitz.open(str(base))
    p1 = doc[0]
    p1.add_redact_annot(p1.rect); p1.apply_redactions()
    # one sentence per line: insert_text does not wrap, and text past the page
    # edge is clipped out of get_text()
    p1.insert_text((72, 72), "Average tensile strength (608 MPa) of the PPS composite, see Figure 1.", fontsize=9)
    p1.insert_text((72, 90), "The PEKK composite (824 MPa) is stronger (Fig. 2).", fontsize=9)
    p1.insert_text((72, 108), "Tg of 160 °C was measured. Fig. 1 also shows this.", fontsize=9)
    p1.insert_text((72, 126), "The density of 1.31 g/cm3 was constant. No plot was made.", fontsize=9)
    out = tmp_path / "linked.pdf"
    doc.save(str(out)); doc.close()
    return out


@pytest.fixture
def fake_gemini(monkeypatch):
    fg = FakeGemini(LINK_TEXT_JSON, mining_json=MINING_JSON)
    monkeypatch.setattr(E, "_request_with_retry", fg)
    return fg


def _rows(conn):
    return conn.execute(
        "SELECT material_name, property_name, status, figure_id, figure_ref, figure_link_score, "
        "figure_link_signals, image_url, image FROM Composites_materials "
        "WHERE IFNULL(origin,'text')='text' ORDER BY id").fetchall()


def test_end_to_end_links_text_rows_and_stores_png(tmp_path, fake_gemini):
    pdf = _link_pdf(tmp_path)
    conn = bi.init_db(tmp_path / "m.sqlite")
    opts = bi.LinkOptions(out_dir=tmp_path / "figs", upload_s3=False)
    res = bi.process_pdf(pdf, conn, "k", link_opts=opts)
    assert res.error is None and res.link_error is None
    assert fake_gemini.calls == ["text"]                       # linking spends no vision call
    assert res.inserted == 4 and res.rows_linked == 3 and res.link_figures_found >= 2
    assert res.link_stats["via_citation"] == 1 and res.link_stats["via_near_quote"] == 2
    rows = _rows(conn)
    by_prop = {(r[0], r[1]): r for r in rows}
    pps = by_prop[("PPS composite", "Tensile strength")]
    pekk = by_prop[("PEKK composite", "Tensile strength")]
    tg = by_prop[("PEKK composite", "Glass transition temperature")]
    dens = by_prop[("PEKK composite", "Density")]
    figs = {r[0]: r for r in conn.execute("SELECT figure_id, page, caption, png_bytes FROM figures")}
    # PPS -> Figure 1 (raster, page 2) via in-quote citation; row is on page 1 -> 0.90
    assert pps[3] in figs and figs[pps[3]][1] == 2 and figs[pps[3]][2].startswith("Figure 1")
    assert (pps[4], pps[5], pps[6]) == ("Fig. 1", 0.9, "figure_citation")
    # PEKK -> Fig. 2 (vector, page 3): the citation closes the quote's own sentence
    assert pekk[3] in figs and figs[pekk[3]][1] == 3 and figs[pekk[3]][2].startswith("Fig. 2")
    assert (pekk[4], pekk[5], pekk[6]) == ("Fig. 2", 0.8, "citation_near_quote")
    # Tg -> Figure 1 via the sentence after the quote (weakest tier)
    assert tg[3] == pps[3] and (tg[4], tg[5], tg[6]) == ("Fig. 1", 0.7, "citation_next_sentence")
    # density cites nothing -> unlinked; nothing embedded by default; status untouched
    assert dens[3] is None and dens[4] is None and all(r[2] == "ok" for r in rows)
    assert all(r[7] is None and r[8] is None for r in rows)
    # PNG bytes stored once per LINKED figure only, and they are real PNGs
    assert all(figs[r[3]][3][:8] == b"\x89PNG\r\n\x1a\n" for r in (pps, pekk, tg))
    assert sum(1 for f in figs.values() if f[3]) == 2
    # labelling sheet
    n = L.export_figure_links(conn, tmp_path / "links.csv")
    lines = (tmp_path / "links.csv").read_text(encoding="utf-8").splitlines()
    assert n == 3 and lines[0].split(",")[:2] == ["table_name", "row_id"] and len(lines) == 4
    assert "Fig. 1" in lines[1] and lines[1].endswith(",")   # link_correct left blank
    # summary block
    s = bi.summarize([res])
    assert s["figure_links"]["rows_linked"] == 3 and s["figure_links"]["link_rate"] == pytest.approx(3 / 4)
    assert s["figure_links"]["via_citation"] == 1 and s["figure_links"]["link_errors_by_kind"] == {}


def test_embed_puts_png_on_each_linked_row(tmp_path, fake_gemini):
    pdf = _link_pdf(tmp_path)
    conn = bi.init_db(tmp_path / "m.sqlite")
    res = bi.process_pdf(pdf, conn, "k", link_opts=bi.LinkOptions(out_dir=tmp_path / "figs",
                                                                  embed_images=True, upload_s3=False))
    assert res.rows_linked == 3
    imgs = [r[8] for r in _rows(conn)]
    assert sum(1 for i in imgs if i) == 3 and all(i[:4] == b"\x89PNG" for i in imgs if i)
    # review queue / CSV exports never carry the blob column
    assert "image" not in bi._REVIEW_COLUMNS and "png_bytes" not in bi._REVIEW_COLUMNS


def test_backfill_links_rows_ingested_before_linking(tmp_path, fake_gemini):
    pdf = _link_pdf(tmp_path)
    conn = bi.init_db(tmp_path / "m.sqlite")
    first = bi.process_pdf(pdf, conn, "k")                       # no linking
    assert first.inserted == 4 and all(r[3] is None for r in _rows(conn))
    opts = bi.LinkOptions(out_dir=tmp_path / "figs", upload_s3=False)
    again = bi.process_pdf(pdf, conn, "k", link_opts=opts)      # seen sha1 -> backfill
    assert again.error == "skipped_seen_sha1" and again.rows_linked == 3 and again.inserted == 0
    assert fake_gemini.calls == ["text"]                        # still only the first text call
    rows = _rows(conn)
    assert sum(1 for r in rows if r[3]) == 3 and all(r[2] == "ok" for r in rows)
    assert conn.execute("SELECT count(*) FROM figures WHERE png_bytes IS NOT NULL").fetchone()[0] == 2
    # third run: the one still-unlinked row is retried (local harvest, PNGs already
    # on disk), nothing new links, nothing is rewritten
    third = bi.process_pdf(pdf, conn, "k", link_opts=opts)
    assert third.rows_linked == 0 and third.link_figures_found == 2 and third.link_error is None
    assert _rows(conn) == rows
    assert conn.execute("SELECT count(*) FROM figures WHERE png_bytes IS NOT NULL").fetchone()[0] == 2


def test_link_stage_failure_leaves_rows_unlinked_but_inserted(tmp_path, fake_gemini, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("mupdf exploded")
    monkeypatch.setattr(F, "harvest_figures", boom)
    pdf = _link_pdf(tmp_path)
    conn = bi.init_db(tmp_path / "m.sqlite")
    res = bi.process_pdf(pdf, conn, "k", link_opts=bi.LinkOptions(out_dir=tmp_path / "figs"))
    assert res.error is None and res.inserted == 4 and res.rows_linked == 0
    assert res.link_error.startswith("link_stage_error:RuntimeError")
    assert all(r[3] is None for r in _rows(conn))
    assert bi.summarize([res])["figure_links"]["link_errors_by_kind"] == {"link_stage_error": 1}


def test_backfill_failure_rolls_back_partial_figure_writes(tmp_path, fake_gemini, monkeypatch):
    """A link stage that dies after store_linked_figure has written must not
    let that write ride the connection's NEXT commit as orphan provenance."""
    pdf = _link_pdf(tmp_path)
    conn = bi.init_db(tmp_path / "m.sqlite")
    first = bi.process_pdf(pdf, conn, "k")                       # no linking
    assert first.inserted == 4
    real = bi.store_linked_figure
    stored = []
    def store_then_boom(c, fig):
        real(c, fig)
        stored.append(fig.figure_id)
        raise RuntimeError("s3 exploded")
    monkeypatch.setattr(bi, "store_linked_figure", store_then_boom)
    res = bi.process_pdf(pdf, conn, "k",
                         link_opts=bi.LinkOptions(out_dir=tmp_path / "figs", upload_s3=False))
    assert res.link_error.startswith("link_stage_error:RuntimeError") and len(stored) == 1
    conn.commit()            # the next PDF in a real run commits on this connection
    assert conn.execute("SELECT count(*) FROM figures").fetchone()[0] == 0
    assert all(r[3] is None for r in _rows(conn))


def test_link_and_figure_stage_together_keep_figure_status(tmp_path, fake_gemini):
    """--figures + --link-figures: the figure stage's kind/mining_status must
    survive the link stage's provenance write for the same figure."""
    pdf = _link_pdf(tmp_path)
    conn = bi.init_db(tmp_path / "m.sqlite")
    res = bi.process_pdf(pdf, conn, "k",
                         figure_opts=bi.FigureOptions(out_dir=tmp_path / "figs"),
                         link_opts=bi.LinkOptions(out_dir=tmp_path / "figs", upload_s3=False))
    assert res.rows_linked == 3 and res.figure_rows >= 1
    linked_ids = {r[3] for r in _rows(conn) if r[3]}
    for fid in linked_ids:
        kind, status, png = conn.execute(
            "SELECT figure_kind, mining_status, png_bytes FROM figures WHERE figure_id=?", (fid,)).fetchone()
        assert kind == "property_plot" and status in ("mined", "not_mined", "mining_failed") and png
    # figure rows point at the same figure the text rows cite, and stay quarantined
    frows = conn.execute("SELECT figure_id, status FROM Composites_materials WHERE origin='figure'").fetchall()
    assert frows and all(r[1] != "ok" for r in frows)
