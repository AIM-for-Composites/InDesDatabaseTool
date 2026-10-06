"""Run the extraction eval harness.

Usage:
    export GEMINI_API_KEY=...
    python -m eval                       # score every gold/*.json against live extraction
    python -m eval --report eval_report.json
    python -m eval --baseline prev.json  # also print delta vs a prior report
    python -m eval --selfcheck           # offline: prove the scoring logic (no API)
    python -m eval --gold-check          # offline: every gold value/alias is in its PDF text
    python -m eval --link-check          # offline: figure-linkage recall on labeled gold values
    python -m eval --ablation [--cached] # checks on vs off (eval/robustness.py; --cached: no call)
    python -m eval --repeat 2            # live: read every gold PDF twice, count rows that differ
    python -m eval --gold-dir eval/gold_gt ...   # the converted GT/ set (eval/gt_convert.py)
    python -m eval --canary              # live: canary documents vs the stored expectation (eval/canary.py)
    python -m eval --canary-record       # live: store the current canary result as the expectation

For each gold PDF it runs extraction.extract_from_pdf + verify_against_text, then
scores material/property presence and value-within-tolerance. Writes a JSON
report and prints a summary. Run it after each P0 change to prove the change
helps (or holds) versus the baseline.

Evidence retention: every live run also dumps each case's full Extraction to
``eval/last_run/<case>.extraction.json`` (gitignored) and records a
``pred_summary`` (predicted material names + property names) in the report, so a
surprising score — e.g. a 0.0 on a case whose gold is verifiably in the PDF —
can be diagnosed without re-spending the API call.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import extraction as E
from eval import scoring

GOLD_DIR = Path(__file__).parent / "gold"
LAST_RUN_DIR = Path(__file__).parent / "last_run"


def _load_gold() -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(GOLD_DIR.glob("*.json"))]


def _pred_summary(ext: E.Extraction) -> dict[str, Any]:
    """Compact view of what the model returned, for the report."""
    return {
        "doc_status": ext.doc_status,
        "materials": [
            {
                "material_name": m.material_name,
                "material_class": m.material_class,
                "trade_grade": m.trade_grade,
                "n_properties": len(m.properties),
                "property_names": sorted({p.property_name for p in m.properties})[:60],
            }
            for m in ext.materials
        ],
    }


def run_live(report_path: Path) -> dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set; cannot run live eval.",
              file=sys.stderr)
        print("Use `python -m eval --selfcheck` to validate the harness offline.",
              file=sys.stderr)
        return {}

    LAST_RUN_DIR.mkdir(exist_ok=True)
    reports: list[dict[str, Any]] = []
    fig_reports: list[dict[str, Any]] = []
    for gold in _load_gold():
        pdf_path = GOLD_DIR / gold["pdf"]
        if not pdf_path.exists():
            print(f"  missing gold PDF: {pdf_path}", file=sys.stderr)
            continue
        pdf_bytes = pdf_path.read_bytes()
        if gold.get("kind") == "figure":
            # Figure case: text pass (for material context) + the figure stage;
            # ONLY the figure-derived values are scored. Scored separately so the
            # text aggregate stays comparable with earlier reports.
            ext, fig_ext, stage = _run_figure_case(pdf_bytes, pdf_path, api_key)
            (LAST_RUN_DIR / f"{pdf_path.stem}.figure_extraction.json").write_text(
                json.dumps({"figures": [dataclasses.asdict(_strip_png(f)) for f in stage.figures],
                            "figure_materials": dataclasses.asdict(fig_ext),
                            "vision_calls": stage.vision.total,
                            "harvest": dataclasses.asdict(stage.harvest)},
                           indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            rep = scoring.score_extraction(fig_ext, gold)
            rep["kind"] = "figure"
            rep["figures_found"] = len(stage.figures)
            rep["figures_mined"] = stage.mined_figures
            rep["vision_calls"] = stage.vision.total
            rep["pred_summary"] = _pred_summary(fig_ext)
            fig_reports.append(rep)
            print(f"  {rep['pdf']} [figure]: figures={rep['figures_found']} mined={rep['figures_mined']} "
                  f"prop R/P={rep['prop_recall']}/{rep['prop_precision']} "
                  f"value_acc={rep['value_accuracy']} (vision calls {rep['vision_calls']})")
            continue
        ext = E.extract_from_pdf(pdf_bytes, pdf_path.name, api_key)
        E.verify_against_text(ext, E.pdf_page_texts(pdf_bytes))
        # keep the evidence
        (LAST_RUN_DIR / f"{pdf_path.stem}.extraction.json").write_text(
            json.dumps(dataclasses.asdict(ext), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        rep = scoring.score_extraction(ext, gold)
        rep["pred_summary"] = _pred_summary(ext)
        reports.append(rep)
        print(f"  {rep['pdf']}: mat R/P={rep['material_recall']}/{rep['material_precision']} "
              f"prop R/P={rep['prop_recall']}/{rep['prop_precision']} "
              f"value_acc={rep['value_accuracy']}")

    out: dict[str, Any] = {"per_pdf": reports, "aggregate": scoring.aggregate(reports)}
    if fig_reports:
        out["figure_per_pdf"] = fig_reports
        out["figure_aggregate"] = scoring.aggregate(fig_reports)
    report_path.write_text(json.dumps(out, indent=2))
    print(f"\nAggregate (text cases): {json.dumps(out['aggregate'], indent=2)}")
    if fig_reports:
        print(f"Aggregate (figure cases): {json.dumps(out['figure_aggregate'], indent=2)}")
    print(f"Report written to {report_path}; raw extractions in {LAST_RUN_DIR}/")
    return out


def _strip_png(fig):
    """Figure without the PNG bytes (for JSON dumps)."""
    return dataclasses.replace(fig, png_bytes=b"")


def _run_figure_case(pdf_bytes: bytes, pdf_path: Path, api_key: str):
    """Text pass (material context) + figure stage; returns
    (text_extraction, figure_extraction, stage). The figure_extraction holds
    ONLY figure-derived properties, as extraction.Materials, so the standard
    scorer applies unchanged."""
    import figures as F

    import hashlib
    ext = E.extract_from_pdf(pdf_bytes, pdf_path.name, api_key)
    stage = F.run_figure_stage(
        pdf_bytes, pdf_path.name, hashlib.sha1(pdf_bytes).hexdigest(), ext.materials, api_key,
        out_dir=LAST_RUN_DIR / "figures", max_figures=12, mine=True,
    )   # per-case sha1 dir, so two figure cases never overwrite each other's PNGs
    return ext, figure_rows_to_extraction(stage.rows), stage


def figure_rows_to_extraction(rows) -> E.Extraction:
    """Regroup figure PropertyRows into an Extraction (materials x properties)
    so scoring.score_extraction can score them like a text extraction."""
    mats: dict[str, E.Material] = {}
    for r in rows:
        m = mats.get(r.material_key)
        if m is None:
            m = E.Material(material_name=r.material_name, material_abbreviation=r.material_abbreviation,
                           material_class=r.material_class, trade_grade=r.trade_grade)
            mats[r.material_key] = m
        p = E.Property(section=r.section, property_name=r.property_name, value_raw=r.value_raw,
                       unit=r.unit, value_num=r.value_num, value_min=r.value_min,
                       value_max=r.value_max, qualifier=r.qualifier, page=r.page,
                       source_quote=r.source_quote)
        p.unit_canonical, p.value_si = r.unit_canonical, r.value_si
        p.status, p.flag_reason = r.status, r.flag_reason
        m.properties.append(p)
    return E.Extraction(materials=list(mats.values()))


def gold_check() -> int:
    """Offline: prove each gold case is *answerable* from its PDF's text.

    For every gold material, at least one name/alias must occur in the PDF; for
    every gold property, at least one alias must occur AND the gold number
    (value_num, or value_min/max) must occur on digit boundaries. Catches gold
    authoring mistakes (typos, values read from a different table/condition)
    without an API key. A case that passes here but scores 0.0 live is an
    extraction-side problem — look at eval/last_run/<case>.extraction.json.
    """
    import re
    from extraction import _grounded, _normalize_text

    problems = 0
    for gold in _load_gold():
        pdf_path = GOLD_DIR / gold["pdf"]
        if not pdf_path.exists():
            print(f"  {gold['pdf']}: MISSING PDF"); problems += 1; continue
        pages = [_normalize_text(t) for t in E.pdf_page_texts(pdf_path.read_bytes())]
        text = " ".join(pages)
        case_ok = True
        is_figure = gold.get("kind") == "figure"
        if is_figure:
            # Values live in the plot, not (necessarily) the text: check instead
            # that the named figure exists — page in range and a caption block
            # starting with the stated prefix on that page.
            fp = int(gold.get("figure_page") or 0)
            prefix = (gold.get("figure_caption_prefix") or "").lower()
            if not (1 <= fp <= len(pages)):
                print(f"  {gold['pdf']}: figure_page {fp} out of range (1..{len(pages)})"); case_ok = False
            elif prefix and prefix not in pages[fp - 1]:
                print(f"  {gold['pdf']}: caption prefix {prefix!r} not found on page {fp}"); case_ok = False
        for gm in gold.get("materials", []):
            names = [gm.get("material_name", "")] + list(gm.get("aliases", []))
            if not any(_normalize_text(n) and _normalize_text(n) in text for n in names):
                print(f"  {gold['pdf']}: material {gm.get('material_name')!r}: "
                      f"no name/alias found in PDF text"); case_ok = False
            for gp in gm.get("properties", []):
                keys = [gp.get("property_name", "")] + list(gp.get("aliases", []))
                if not any(_normalize_text(k) and _normalize_text(k) in text for k in keys):
                    if is_figure:
                        # A figure-only property (e.g. 'strain at break' read off a
                        # curve endpoint) need not be named in the text; say so
                        # but don't fail the case.
                        print(f"  {gold['pdf']}: note: figure property "
                              f"{gp.get('property_name')!r} is not named in the text "
                              f"(fine for a plot-only value)")
                    else:
                        print(f"  {gold['pdf']}: property {gp.get('property_name')!r}: "
                              f"no name/alias found in PDF text"); case_ok = False
                if is_figure:
                    continue      # figure values are read off the plot, not the text
                # Try the ways a datasheet prints the number: 58 / 58.0 / 58.00,
                # and for a range the whole 'lo-hi' token as well as endpoints.
                def forms(n: float) -> list[str]:
                    return list(dict.fromkeys([f"{n:g}", f"{n:.1f}", f"{n:.2f}"]))
                candidates: list[str] = []
                if gp.get("value_num") is not None:
                    candidates += forms(gp["value_num"])
                lo, hi = gp.get("value_min"), gp.get("value_max")
                if lo is not None and hi is not None:
                    candidates += [f"{a}-{b}" for a in forms(lo) for b in forms(hi)]
                    candidates += forms(lo) + forms(hi)
                elif lo is not None:
                    candidates += forms(lo)
                elif hi is not None:
                    candidates += forms(hi)
                if candidates and not any(_grounded(c, pages) for c in candidates):
                    print(f"  {gold['pdf']}: property {gp.get('property_name')!r}: "
                          f"value {candidates[0]} not found in PDF text"); case_ok = False
        print(f"  {gold['pdf']}: {'OK' if case_ok else 'PROBLEMS'}")
        problems += 0 if case_ok else 1
    print("GOLD-CHECK", "PASS" if problems == 0 else f"FAIL ({problems} case(s))")
    return 0 if problems == 0 else 1


def _link_ref_num(s: str) -> Optional[int]:
    """Figure NUMBER a figure_ref label or link cites (letters ignored)."""
    import figure_links as L

    refs = L.parse_figure_refs(s or "")
    return refs[0][0] if refs else None


def _link_value_sentence(pages: list[str], gp: dict[str, Any]):
    """(page, sentence) of the first hit of the gold value in the page texts.

    The boundary guards mirror extraction._grounded (extraction.py) — no
    digit/dot/minus/thousands-comma on the left, no digit/'.d'/',d' on the
    right — so '58' cannot anchor inside '58.9', '18' inside '-18.0', or
    '200' inside '1,200'. The exact decimal form is tried before the loose
    one so '58.0' wins over a stray bare '58'."""
    import re as _re

    forms: list[str] = []
    if gp.get("value_num") is not None:
        v = gp["value_num"]
        forms += [f"{v:.1f}", f"{v:g}"]
    lo, hi = gp.get("value_min"), gp.get("value_max")
    if lo is not None and hi is not None:
        forms += [f"{lo:g}-{hi:g}", f"{lo:g}"]
    for form in dict.fromkeys(forms):
        left = r"(?<![\d.\-])(?<!\d,)" if form[0] not in "+-" else r"(?<![\d.])(?<!\d,)"
        pat = _re.compile(left + _re.escape(form) + r"(?!\d|\.\d|,\d)")
        for pi, t in enumerate(pages, 1):
            m = pat.search(t)
            if m is None:
                continue
            # Trim to the sentence, the shape a grounded source_quote has:
            # a wider window would smuggle in neighbouring citations and
            # measure the window, not the linker.
            a = t.rfind(". ", max(0, m.start() - 300), m.start())
            a = a + 2 if a != -1 else max(0, m.start() - 120)
            b = t.find(". ", m.end(), m.end() + 300)
            b = b + 1 if b != -1 else min(len(t), m.end() + 120)
            return pi, t[a:b]
    return None, None


def _score_linked_rows(rows, labeled, figs_by_id) -> tuple[int, int, int]:
    """(hits, misses, false_links) of linked stub rows vs their gold labels.

    A hit compares figure NUMBERS; when the link carries no parseable ref
    (uncaptioned or unnumbered figure), the linked figure's own caption
    number decides, so the two lenses cannot disagree about the same link."""
    import figure_links as L

    hits = misses = false_links = 0
    for row, (_gm, gp, _pg, _q) in zip(rows, labeled):
        want = _link_ref_num(gp["figure_ref"])
        linked = bool(row.figure_id)
        got = None
        if linked:
            got = _link_ref_num(row.figure_ref)
            if got is None:
                fig = figs_by_id.get(row.figure_id)
                got = L.caption_figure_number(getattr(fig, "caption", "") or "") if fig else None
        if want is None:
            false_links += 1 if linked else 0
        elif got == want:
            hits += 1
        else:
            misses += 1
    return hits, misses, false_links


def link_check() -> int:
    """Offline figure-linkage metric (no API). For each gold property carrying
    a ``figure_ref`` label (the figure the paper's TEXT cites for that value;
    '' = stated without citing any figure), build a stub row at the value's
    own sentence in the PDF text, harvest the PDF's figures locally, run
    ``figure_links`` on the stubs, and compare. Measures the LINKER in
    isolation — extraction quality does not enter. Reported twice: citation
    tiers only (the pipeline default) and with the low-precision fallback
    tier on (the ``--figure-link-fallback`` ablation)."""
    import hashlib

    import figure_links as L
    import figures as F
    from extraction import PropertyRow

    per_case: list[dict[str, Any]] = []
    problems = 0
    for gold in _load_gold():
        pdf_path = GOLD_DIR / gold["pdf"]
        if not pdf_path.exists():
            print(f"  {gold['pdf']}: MISSING PDF")
            problems += 1
            continue
        pdf_bytes = pdf_path.read_bytes()
        pages = E.pdf_page_texts(pdf_bytes)
        labeled: list[tuple[dict, dict, int, str]] = []
        skipped = 0
        for gm in gold.get("materials", []):
            for gp in gm.get("properties", []):
                if "figure_ref" not in gp:
                    continue
                if gp["figure_ref"] and _link_ref_num(gp["figure_ref"]) is None:
                    # A label the ref parser cannot read would silently count
                    # as 'uncited' — that is gold-authoring breakage, not data.
                    print(f"  {gold['pdf']}: unparseable figure_ref label "
                          f"{gp['figure_ref']!r} on {gp.get('property_name')!r}")
                    problems += 1
                    continue
                page, quote = _link_value_sentence(pages, gp)
                if page is None:
                    skipped += 1
                    print(f"  {gold['pdf']}: note: labeled property "
                          f"{gp.get('property_name')!r} not locatable in text — skipped")
                    continue
                labeled.append((gm, gp, page, quote))
        if not labeled:
            continue
        figs = F.harvest_figures(pdf_bytes, gold["pdf"],
                                 hashlib.sha1(pdf_bytes).hexdigest(),
                                 out_dir=LAST_RUN_DIR / "link_check",
                                 max_figures=40, stats=F.HarvestStats())
        figs_by_id = {f.figure_id: f for f in figs}
        case: dict[str, Any] = {"pdf": gold["pdf"], "labeled": len(labeled),
                                "skipped_unlocatable": skipped,
                                "figures_harvested": len(figs)}
        for mode, fallback in (("citation_tiers", False), ("with_fallback", True)):
            rows = [PropertyRow(material_name=gm.get("material_name", ""),
                                material_abbreviation="", material_key="",
                                material_class=gm.get("material_class", ""),
                                section="", property_name=gp.get("property_name", ""),
                                value="", unit=gp.get("unit", ""), english="",
                                test_condition="", comments="", value_raw="",
                                page=page, source_quote=quote)
                    for gm, gp, page, quote in labeled]
            L.link_rows_to_figures(rows, figs, pages, allow_fallback=fallback)
            hits, misses, false_links = _score_linked_rows(rows, labeled, figs_by_id)
            cited = hits + misses
            case[mode] = {"cited": cited, "linked_correct": hits,
                          "recall": round(hits / cited, 4) if cited else None,
                          "uncited": len(labeled) - cited, "false_links": false_links}
        per_case.append(case)

    overall: dict[str, Any] = {}
    for mode in ("citation_tiers", "with_fallback"):
        cited = sum(c[mode]["cited"] for c in per_case)
        hits = sum(c[mode]["linked_correct"] for c in per_case)
        overall[mode] = {"cited": cited, "linked_correct": hits,
                         "recall": round(hits / cited, 4) if cited else None,
                         "uncited": sum(c[mode]["uncited"] for c in per_case),
                         "false_links": sum(c[mode]["false_links"] for c in per_case)}
    print(json.dumps({"per_pdf": per_case, "overall": overall}, indent=2))
    print("LINK-CHECK", "OK" if problems == 0 else f"PROBLEMS ({problems})")
    return 0 if problems == 0 else 1


def selfcheck() -> int:
    """Offline proof that the scoring logic is correct (no API needed)."""
    gold_list = _load_gold()
    if not gold_list:
        print("no gold files found", file=sys.stderr)
        return 1
    gold = next((g for g in gold_list if g["pdf"] == "tc920_pc_abs.pdf"), gold_list[0])

    # Build a near-perfect prediction straight from the gold, but deliberately
    # express some values in *different units* (ksi/Msi) to prove SI comparison,
    # and drop one property to prove recall < 1.
    def mk_props(gm, unit_swap=False, drop_last=False):
        props = []
        glist = gm["properties"][:-1] if drop_last else gm["properties"]
        for gp in glist:
            unit = gp.get("unit", "")
            vnum = gp.get("value_num")
            if unit_swap and unit == "MPa" and vnum is not None:
                unit, vnum = "ksi", vnum / 6.894757  # same physical value
            p = E.Property(section="Mechanical", property_name=gp["property_name"],
                           value_raw=str(vnum), unit=unit,
                           value_num=vnum, value_min=gp.get("value_min"),
                           value_max=gp.get("value_max"))
            _, p.value_si, _ = E.canonicalize(p)
            props.append(p)
        return props

    mats = [
        E.Material(material_name=gm["material_name"], material_class=gm["material_class"],
                   properties=mk_props(gm, unit_swap=(i == 1), drop_last=(i == 0)))
        for i, gm in enumerate(gold["materials"])
    ]
    pred = E.Extraction(materials=mats)
    rep = scoring.score_extraction(pred, gold)
    print(json.dumps(rep, indent=2))

    ok = True
    # all 3 materials should be matched
    if rep["material_recall"] != 1.0:
        ok = False; print("FAIL material_recall", rep["material_recall"])
    # one property dropped from material 0 -> prop_recall < 1
    if not (0.0 < rep["prop_recall"] < 1.0):
        ok = False; print("FAIL prop_recall not in (0,1)", rep["prop_recall"])
    # ksi-swapped values must still match in SI -> value_accuracy should be 1.0
    if rep["value_accuracy"] != 1.0:
        ok = False; print("FAIL value_accuracy (SI unit-robust compare)", rep["value_accuracy"])

    # --- figure case (offline): a synthetic figure readout that is 10% off
    # every gold value must still score 1.0 under the wide tolerance, and one
    # 30% off must not.
    fig_gold = next((g for g in gold_list if g.get("kind") == "figure"), None)
    if fig_gold is not None:
        import figures as F
        fake_fig = F.Figure(figure_id="selfcheck0000000", source_pdf=fig_gold["pdf"], source_sha1="x",
                            page=fig_gold.get("figure_page", 1), bbox=(0, 0, 1, 1),
                            caption="Figure 6. selfcheck", image_path="", image_sha256="",
                            width_px=1, height_px=1, route="raster", figure_kind="property_plot")
        mined = F.MinedFigure(figure=fake_fig)
        for gm in fig_gold["materials"]:
            for j, gp in enumerate(gm["properties"]):
                v = gp["value_num"] * (1.10 if j == 0 else 0.90)     # +10% / -10%
                p = E.Property(section="Mechanical", property_name=gp["property_name"],
                               value_raw=f"~{v:g}", unit=gp.get("unit", ""), value_num=v)
                mined.values.append((gm["material_name"], gm["material_name"], p))
        rows = F.figure_properties_to_rows(
            [mined], [E.Material(material_name=gm["material_name"], material_class="Composite")
                      for gm in fig_gold["materials"]], fig_gold["pdf"], "x")
        frep = scoring.score_extraction(figure_rows_to_extraction(rows), fig_gold)
        print(json.dumps({k: frep[k] for k in ("pdf", "material_recall", "prop_recall",
                                                "value_accuracy", "value_checked", "misses")}, indent=2))
        if frep["material_recall"] != 1.0 or frep["prop_recall"] != 1.0 or frep["value_accuracy"] != 1.0:
            ok = False; print("FAIL figure case: 10%-off readout should score 1.0 under 15% tolerance")
        if any(r.status == "ok" for r in rows):
            ok = False; print("FAIL figure rows must never be status ok")
        # 30% off must miss
        for _, _, p in mined.values:
            p.value_num = p.value_num * 1.3
        rows2 = F.figure_properties_to_rows(
            [mined], [E.Material(material_name=gm["material_name"], material_class="Composite")
                      for gm in fig_gold["materials"]], fig_gold["pdf"], "x")
        frep2 = scoring.score_extraction(figure_rows_to_extraction(rows2), fig_gold)
        if frep2["value_accuracy"] != 0.0:
            ok = False; print("FAIL figure case: 30%-off readout should score 0.0", frep2["value_accuracy"])
    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=Path("eval_report.json"))
    ap.add_argument("--baseline", type=Path, default=None,
                    help="Prior report JSON to diff the aggregate against")
    ap.add_argument("--selfcheck", action="store_true",
                    help="Validate the scoring logic offline (no API)")
    ap.add_argument("--gold-check", action="store_true",
                    help="Offline: verify every gold value/alias is present in its PDF text")
    ap.add_argument("--link-check", action="store_true",
                    help="Offline: figure-linkage recall/false-links on gold figure_ref labels")
    ap.add_argument("--gold-dir", type=Path, default=None,
                    help="Gold folder (default eval/gold); eval/gold_gt holds the converted GT/ files")
    ap.add_argument("--ablation", action="store_true",
                    help="Checks on vs off on the gold cases (7.5; --cached: re-verify saved extractions, no call)")
    ap.add_argument("--cached", action="store_true", help="with --ablation: use eval/last_run extractions")
    ap.add_argument("--repeat", type=int, default=0,
                    help="Read every gold PDF N times and count rows that differ (7.6; N calls per case)")
    ap.add_argument("--second-reading", action="store_true",
                    help="Second reading of weak rows on the gold cases (6.12; needs --model, one call per row)")
    ap.add_argument("--model", default="", help="with --second-reading: the second model")
    ap.add_argument("--canary", action="store_true",
                    help="Live: re-extract the canary documents and compare with eval/canary_expected.json")
    ap.add_argument("--canary-record", action="store_true",
                    help="Live: store the current canary result as the expectation")
    ap.add_argument("--canary-margin", type=float, default=None,
                    help="Allowed drop in mean recall / value accuracy (ok share: twice this, either way)")
    args = ap.parse_args()
    if args.gold_dir is not None:
        global GOLD_DIR
        GOLD_DIR = args.gold_dir.resolve()

    if args.ablation or args.repeat or args.second_reading:
        from eval import robustness
        kind = "ablation" if args.ablation else "second_reading" if args.second_reading else "repeat"
        return robustness.main(kind, GOLD_DIR, cached=args.cached, n=args.repeat, model=args.model)
    if args.canary or args.canary_record:
        from eval import canary
        return canary.main(record=args.canary_record,
                           margin=canary.DEFAULT_MARGIN if args.canary_margin is None else args.canary_margin)

    if args.selfcheck:
        return selfcheck()
    if args.gold_check:
        return gold_check()
    if args.link_check:
        return link_check()

    out = run_live(args.report)
    if not out:
        return 2
    if args.baseline and args.baseline.exists():
        base = json.loads(args.baseline.read_text()).get("aggregate", {})
        print("\nDelta vs baseline:")
        for k, v in out["aggregate"].items():
            if isinstance(v, (int, float)) and k in base:
                d = round(v - base[k], 4)
                print(f"  {k}: {base[k]} -> {v} ({'+' if d >= 0 else ''}{d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
