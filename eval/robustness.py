"""Checks on vs off, and reading a document twice (fix plan of 6 Oct 2026,
7.5 and 7.6).

    python -m eval --ablation [--cached] [--gold-dir eval/gold_gt]
    python -m eval --repeat 2 [--gold-dir ...]

--ablation (7.5, D4): for every text gold case, score the extraction twice —
with the checks OFF (every row the model returned counts) and ON (only rows
whose status is 'ok'). The difference is what the checks buy: precision
gained, recall lost. Live by default (one extraction per case, saved to
eval/last_run/<case>.extraction.json); with --cached it re-verifies those
saved extractions under the current rules without a call, so a rule change
can be measured for free.

--repeat N (7.6, D5): extract every case N times and compare the row sets
(material, property, printed value): rows found in every run, rows found in
only some, and the Jaccard overlap per case. A row that comes and goes
between two reads of the same PDF is a row the database cannot be sure of.
N calls per case.

Both write a JSON report (eval/ablation_report.json, eval/repeat_report.json)
and print a table.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Optional

import extraction as E
from eval import scoring

LAST_RUN = Path(__file__).parent / "last_run"


def only_ok(ext: E.Extraction) -> E.Extraction:
    """The extraction with every non-'ok' row dropped (checks ON)."""
    mats = []
    for m in ext.materials:
        props = [p for p in m.properties if p.status == "ok"]
        if props:
            mats.append(dataclasses.replace(m, properties=props))
    return dataclasses.replace(ext, materials=mats)


def ablate_one(gold: dict, ext: E.Extraction) -> dict:
    off = scoring.score_extraction(ext, gold)
    on = scoring.score_extraction(only_ok(ext), gold)
    keys = ("prop_recall", "prop_precision", "value_accuracy")
    return {"pdf": gold.get("pdf"), "off": {k: off[k] for k in keys}, "on": {k: on[k] for k in keys},
            "rows_off": sum(len(m.properties) for m in ext.materials),
            "rows_on": sum(len(m.properties) for m in only_ok(ext).materials)}


def _key(m: E.Material, p: E.Property) -> tuple:
    norm = lambda s: re.sub(r"\s+", " ", (s or "").strip().lower())     # noqa: E731
    return (norm(m.material_name), norm(p.property_name), norm(p.value_raw))


def compare_runs(exts: list[E.Extraction]) -> dict:
    sets = [{_key(m, p) for m in e.materials for p in m.properties} for e in exts]
    union = set().union(*sets) if sets else set()
    stable = set.intersection(*sets) if sets else set()
    pair_j = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(sets, 2)]
    return {"runs": len(sets), "rows_per_run": [len(s) for s in sets], "rows_in_every_run": len(stable),
            "rows_in_some_runs": len(union - stable),
            "unstable_share": round(len(union - stable) / len(union), 4) if union else 0.0,
            "jaccard_mean": round(sum(pair_j) / len(pair_j), 4) if pair_j else 1.0}


def _ext_from_json(d: dict) -> E.Extraction:
    mats = []
    for m in d.get("materials") or []:
        props = [E.Property(**{k: v for k, v in p.items() if k in {f.name for f in dataclasses.fields(E.Property)}})
                 for p in m.get("properties") or []]
        mats.append(E.Material(**{**{k: v for k, v in m.items()
                                      if k in {f.name for f in dataclasses.fields(E.Material)} and k != "properties"},
                                  "properties": props}))
    return E.Extraction(materials=mats, doc_status=d.get("doc_status", "ok"))


def _cases(gold_dir: Path) -> list[dict]:
    out = []
    for p in sorted(gold_dir.glob("*.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        if g.get("kind") != "figure" and (gold_dir / g["pdf"]).exists():
            out.append(g)
    return out


def ablation(gold_dir: Path, cached: bool = False, extract: Optional[Callable] = None,
             api_key: str = "") -> dict:
    extract = extract or E.extract_from_pdf
    LAST_RUN.mkdir(exist_ok=True)
    per = []
    for g in _cases(gold_dir):
        pdf = (gold_dir / g["pdf"]).read_bytes()
        cache = LAST_RUN / f"{Path(g['pdf']).stem}.extraction.json"
        if cached:
            if not cache.exists():
                print(f"  {g['pdf']}: no cached extraction, skipped")
                continue
            ext = _ext_from_json(json.loads(cache.read_text(encoding="utf-8")))
        else:
            ext = extract(pdf, Path(g["pdf"]).name, api_key)
        E.verify_against_text(ext, E.pdf_page_texts(pdf))
        if not cached:
            cache.write_text(json.dumps(dataclasses.asdict(ext), indent=1, ensure_ascii=False, default=str),
                             encoding="utf-8")
        per.append(ablate_one(g, ext))
    mean = lambda side, k: round(sum(r[side][k] for r in per) / len(per), 4) if per else 0.0  # noqa: E731
    return {"verifier_version": E.VERIFIER_VERSION, "cached": cached, "cases": per,
            "mean": {side: {k: mean(side, k) for k in ("prop_recall", "prop_precision", "value_accuracy")}
                     for side in ("off", "on")}}


def repeat(gold_dir: Path, n: int, extract: Optional[Callable] = None, api_key: str = "") -> dict:
    extract = extract or E.extract_from_pdf
    per = []
    for g in _cases(gold_dir):
        pdf = (gold_dir / g["pdf"]).read_bytes()
        exts = [extract(pdf, Path(g["pdf"]).name, api_key) for _ in range(max(2, n))]
        per.append({"pdf": g["pdf"], **compare_runs(exts)})
    return {"cases": per, "unstable_share_mean":
            round(sum(c["unstable_share"] for c in per) / len(per), 4) if per else 0.0}


def _gold_verdict(gold: dict, mat: E.Material, prop: E.Property) -> Optional[bool]:
    """Is this row right by the gold file? None when the gold does not cover it."""
    for gm in gold.get("materials", []):
        if not scoring._material_matches(mat, gm):
            continue
        for gp in gm.get("properties", []):
            if scoring._property_matches(prop, gp):
                return scoring._value_within_tol(prop, gp)
    return None


def second_reading_eval(gold_dir: Path, model: str, api_key: str = "", cached: bool = False,
                        extract: Optional[Callable] = None, request: Optional[Callable] = None) -> dict:
    """6.12, measured before it is switched on: the weak rows of every gold
    case get a second reading; how often does 'agree' mean right and
    'disagree' mean wrong (by the gold file), and what does it cost?"""
    import second_reading as SR
    extract = extract or E.extract_from_pdf
    tally: dict = {"weak_rows": 0, "agree": [0, 0, 0], "disagree": [0, 0, 0], "not_found": [0, 0, 0],
                   "tokens_in": 0, "tokens_out": 0}         # per verdict: [gold right, gold wrong, not in gold]
    for g in _cases(gold_dir):
        pdf = (gold_dir / g["pdf"]).read_bytes()
        cache = LAST_RUN / f"{Path(g['pdf']).stem}.extraction.json"
        ext = (_ext_from_json(json.loads(cache.read_text(encoding="utf-8"))) if cached and cache.exists()
               else extract(pdf, Path(g["pdf"]).name, api_key))
        pages = E.pdf_page_texts(pdf)
        E.verify_against_text(ext, pages)
        for m in ext.materials:
            for p in m.properties:
                row = {"origin": "text", "status": p.status, "evidence_level": p.evidence_level,
                       "source_quote": p.source_quote, "page": p.page, "flag_reason": p.flag_reason,
                       "property_name": p.property_name, "material_name": m.material_name,
                       "test_condition": p.test_condition, "value_raw": p.value_raw, "unit": p.unit}
                if not SR.is_weak(row) or not (1 <= int(p.page) <= len(pages)):
                    continue
                tally["weak_rows"] += 1
                reading, tin, tout = SR.read_one(pages[int(p.page) - 1], row, model, api_key, request)
                tally["tokens_in"] += tin
                tally["tokens_out"] += tout
                truth = _gold_verdict(g, m, p)
                tally[SR.compare(row, reading)][0 if truth is True else 1 if truth is False else 2] += 1
    ag, dis = tally["agree"], tally["disagree"]
    tally["agree_right_share"] = round(ag[0] / (ag[0] + ag[1]), 4) if ag[0] + ag[1] else None
    tally["disagree_wrong_share"] = round(dis[1] / (dis[0] + dis[1]), 4) if dis[0] + dis[1] else None
    tally["model"] = model
    return tally


def main(kind: str, gold_dir: Path, cached: bool = False, n: int = 2, model: str = "") -> int:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key and not (kind == "ablation" and cached) and kind != "second_reading":
        print("GEMINI_API_KEY is not set (only --ablation --cached runs without it).", file=sys.stderr)
        return 2
    if kind == "second_reading":
        if not api_key or not model:
            print("--second-reading needs GEMINI_API_KEY and --model", file=sys.stderr)
            return 2
        out = second_reading_eval(gold_dir, model, api_key, cached=cached)
        path = Path(__file__).parent / "second_reading_report.json"
        print(f"weak rows {out['weak_rows']} on the gold cases, model {model}; verdicts as "
              f"[right by gold, wrong by gold, not in gold]: agree {out['agree']}, disagree {out['disagree']}, "
              f"not found {out['not_found']}")
        print(f"'agree' was right {out['agree_right_share']}; 'disagree' caught a wrong row "
              f"{out['disagree_wrong_share']}; tokens {out['tokens_in']:,} in / {out['tokens_out']:,} out")
        path.write_text(json.dumps(out, indent=1, default=str))
        print(f"report: {path}")
        return 0
    if kind == "ablation":
        out = ablation(gold_dir, cached, api_key=api_key)
        path = Path(__file__).parent / "ablation_report.json"
        print(f"{'case':42s} {'recall off':>10s} {'on':>6s} {'precision off':>14s} {'on':>6s} {'rows off':>9s} {'on':>5s}")
        for c in out["cases"]:
            print(f"{Path(c['pdf']).name[:42]:42s} {c['off']['prop_recall']:>10.3f} {c['on']['prop_recall']:>6.3f} "
                  f"{c['off']['prop_precision']:>14.3f} {c['on']['prop_precision']:>6.3f} "
                  f"{c['rows_off']:>9d} {c['rows_on']:>5d}")
        print("mean:", json.dumps(out["mean"]))
    else:
        out = repeat(gold_dir, n, api_key=api_key)
        path = Path(__file__).parent / "repeat_report.json"
        for c in out["cases"]:
            print(f"  {Path(c['pdf']).name}: rows per run {c['rows_per_run']}, in every run "
                  f"{c['rows_in_every_run']}, in some only {c['rows_in_some_runs']} "
                  f"(unstable {c['unstable_share']:.1%}, Jaccard {c['jaccard_mean']})")
        print(f"mean unstable share: {out['unstable_share_mean']:.1%}")
    path.write_text(json.dumps(out, indent=1, default=str))
    print(f"report: {path}")
    return 0
