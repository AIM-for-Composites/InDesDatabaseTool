"""cost_ab.py — pick the Gemini model / thinking setting on evidence (30 Sep 2026; prompt 2.1 on 5 Oct).

Runs the agent's own text extraction (this folder's extraction.py: same
prompt, schema, grounding and rows as the Space) over the 10-paper gold set
under several (model, thinking) configurations and reports, per config:

  * real cost: tokens in / out / thinking, priced per model ($ per PDF);
  * yield: rows per PDF, flagged share;
  * processing routes (prompt 2.1): share of rows that carry a route, and the
    share of those routes whose quote and numbers were found in the PDF text;
  * recall against the hand-labelled GT rows (material properties only:
    rows tagged Process / Service / Impact condition / Derived /
    "not a material property" are dropped), and precision = share of the
    agent's rows whose value matches some GT value;
  * agreement with the first config (share of its rows the others reproduce).

Matching is the rough rule from the 15 Sep gold-set read-through: a number
within 1 % (either side, ranges by their ends) and one shared property word
of 3+ letters; units and material names are not compared. It ranks configs
against each other; it is not the paper's P/R harness.

Every Gemini answer is cached under the output folder, so a rerun (a new
config, a scoring tweak) re-spends nothing for pairs already done.

Usage (PowerShell, from the project folder, with credits on the key):
    $env:GEMINI_API_KEY = "..."
    python cost_ab\\cost_ab.py --estimate               # price the run first, no calls
    python cost_ab\\cost_ab.py                          # the 3 default configs, all 10 papers
    python cost_ab\\cost_ab.py --configs gemini-3.5-flash:low gemini-3.5-flash-lite:low
    python cost_ab\\cost_ab.py --papers s10853 srep23058 --skip-long
Defaults: --papers-dir Papers, --gt-dir GT, --out cost_ab_results.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))           # this folder's extraction.py, not an older copy

import extraction as E  # noqa: E402

# USD per million tokens (input, output) — keep in sync with agent/config.py
PRICES = {
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}
DEFAULT_CONFIGS = [
    "gemini-3.5-flash:low",            # the Space from "e" until 1 Oct
    "gemini-3.5-flash-lite:low",
    "gemini-2.5-flash-lite:off",       # what the Space is set to since 1 Oct (recall never measured)
]
# Game plan, 1 Oct: take the cheapest config whose recall is within RECALL_SLACK
# of the best one, as long as it stays under BUDGET_PER_PDF.
RECALL_SLACK = 0.05
BUDGET_PER_PDF = 0.17
DROP_SECTIONS = {"impact condition", "process", "service", "processing"}
DROP_COMMENT = re.compile(r"derived|not a material property", re.I)
NUM = re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:\s*[x×]\s*10\s*[\^]?\s*[-−⁻]?\s*[0-9⁰¹²³⁴⁵⁶⁷⁸⁹]+)?")
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻−", "0123456789--")


def price(model: str) -> tuple[float, float]:
    m = model.lower()
    for k in sorted(PRICES, key=len, reverse=True):
        if m.startswith(k):
            return PRICES[k]
    return PRICES["gemini-3.5-flash"]


def usd(model: str, tin: int, tout: int) -> float:
    pin, pout = price(model)
    return (tin * pin + tout * pout) / 1e6


# --- GT ------------------------------------------------------------------------

def _numbers(s: str) -> list[float]:
    out = []
    for tok in NUM.findall(str(s or "").translate(SUP)):
        t = tok.replace(",", ".").replace(" ", "")
        m = re.match(r"([-+]?\d+(?:\.\d+)?)(?:[x×]10\^?(-?\d+))?$", t)
        if not m:
            continue
        v = float(m.group(1))
        if m.group(2):
            v *= 10 ** int(m.group(2))
        out.append(v)
    return out


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", str(s or "").lower())
            if w not in {"the", "and", "with", "for", "from", "after", "before", "per", "total"}}


def load_gt(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    else:
        try:
            import openpyxl
        except ImportError:
            sys.exit("reading the .xlsx GT files needs openpyxl:  pip install openpyxl")
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        head = [str(h or "").strip() for h in next(it)]
        rows = [dict(zip(head, [("" if v is None else v) for v in r])) for r in it]
    keep = []
    for r in rows:
        sec = str(r.get("section", "")).strip().lower()
        com = str(r.get("conditions/comments", "") or "")
        if sec in DROP_SECTIONS or DROP_COMMENT.search(com):
            continue
        nums = _numbers(r.get("value", ""))
        if not nums:
            continue
        keep.append({"property": str(r.get("property_name", "")), "nums": nums,
                     "words": _words(r.get("property_name", "")), "raw": str(r.get("value", ""))})
    return keep


def gt_for(pdf: Path, gt_dir: Path) -> Path | None:
    stem = pdf.stem.replace("-main", "").replace("-v2", "")
    for g in gt_dir.glob("GroundTruth_*"):
        gs = g.stem[len("GroundTruth_"):].replace("-main", "").replace("_", ".")
        if gs.replace(".", "") == stem.replace("_", ".").replace(".", "") or stem in g.stem:
            return g
    return None


# --- rows ------------------------------------------------------------------------

def row_nums(r) -> list[float]:
    vals = [v for v in (r.value_num, r.value_min, r.value_max) if isinstance(v, (int, float))]
    return vals or _numbers(r.value_raw)


def _close(a: float, b: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= 0.01 * max(abs(a), abs(b))


def matches(nums_a, words_a, nums_b, words_b) -> bool:
    return bool(words_a & words_b) and any(_close(x, y) for x in nums_a for y in nums_b)


# --- run ---------------------------------------------------------------------------

@dataclasses.dataclass
class Cell:
    config: str
    paper: str
    status: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_thinking: int = 0
    rows: int = 0
    flagged: int = 0
    gt_rows: int = 0
    gt_matched: int = 0
    rows_matching_gt: int = 0
    rows_with_route: int = 0        # rows that carry a process type (prompt 2.1)
    routes_grounded: int = 0        # ... whose route quote and numbers are in the PDF text
    seconds: float = 0.0


def extract_cached(pdf: Path, model: str, thinking: str, cache: Path, api_key: str):
    # the prompt version is part of the key: an answer to an older prompt is not reusable
    f = cache / f"{pdf.stem}__{model}__{thinking}__p{E.PROMPT_VERSION}.json"
    if f.exists():
        data = json.loads(f.read_text(encoding="utf-8"))
        return E.extraction_from_response(data["response"], model), data.get("seconds", 0.0), True
    E.GEMINI_MODEL, E.THINKING, E._THINKING_UNSUPPORTED = model, thinking, False
    captured = {}
    orig = E.gemini_request

    def spy(url, payload, **kw):
        r = orig(url, payload, **kw)
        if r is not None:
            captured["json"] = r.json()
        return r

    E.gemini_request = spy
    t0 = time.time()
    try:
        E.extract_from_pdf(pdf.read_bytes(), pdf.name, api_key)
    finally:
        E.gemini_request = orig
    secs = time.time() - t0
    if "json" not in captured:
        return None, secs, False
    f.write_text(json.dumps({"response": captured["json"], "seconds": secs}), encoding="utf-8")
    return E.extraction_from_response(captured["json"], model), secs, False


GROUNDED = tuple(getattr(E, "PROCESS_STATUS_GROUNDED", ("grounded", "grounded_off_page")))


def pick_line(summary: dict) -> str:
    """The game plan's rule applied to the table: cheapest config within
    RECALL_SLACK of the best recall."""
    scored = {k: s for k, s in summary.items() if s["gt_recall"] is not None and s["ok"]}
    if not scored:
        return "No pick: no config returned rows for a PDF with ground truth (see the status per paper below)."
    best = max(s["gt_recall"] for s in scored.values())
    near = {k: s for k, s in scored.items() if s["gt_recall"] >= best - RECALL_SLACK}
    k = min(near, key=lambda c: near[c]["usd_per_pdf"])
    s = near[k]
    note = "" if s["usd_per_pdf"] <= BUDGET_PER_PDF else \
        f" It is over the ${BUDGET_PER_PDF:.2f} per PDF the budget allows."
    short = [f"{c} {v['ok']}/{v['pdfs']}" for c, v in summary.items() if v["ok"] < v["pdfs"]]
    if short:
        note += (" Not every config answered every PDF (" + ", ".join(short) + "), so the comparison is "
                 "not like for like: rerun (answers already received are cached) before deciding.")
    return (f"Pick by the game plan's rule (cheapest config within {RECALL_SLACK:.2f} recall of the best, "
            f"{best:.2f}): **{k}** at ${s['usd_per_pdf']:.3f} per PDF, recall {s['gt_recall']:.2f}.{note} "
            f"Recall here is the rough matching rule, good for ranking configs, not the paper's number.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers-dir", default="Papers")
    ap.add_argument("--gt-dir", default="GT")
    ap.add_argument("--out", default="cost_ab_results")
    ap.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS, help="model:thinking ...")
    ap.add_argument("--papers", nargs="*", default=None, help="substrings of PDF names to keep")
    ap.add_argument("--skip-long", action="store_true", help="skip PDFs over 80 pages (the ORNL report)")
    ap.add_argument("--estimate", action="store_true", help="print an up-front cost estimate, no calls")
    a = ap.parse_args()

    papers = sorted(Path(a.papers_dir).glob("*.pdf"))
    if a.papers:
        papers = [p for p in papers if any(s in p.name for s in a.papers)]
    if a.skip_long:
        import fitz
        papers = [p for p in papers if fitz.open(p).page_count <= 80]
    configs = [c.split(":", 1) if ":" in c else (c, "low") for c in a.configs]
    if not papers:
        print(f"no PDFs under {a.papers_dir}"); return 1

    if a.estimate:
        import fitz
        pages = sum(fitz.open(p).page_count for p in papers)
        # observed 28-29 Sep: ~36k in / ~40k out per PDF on 3.5 flash dynamic (avg ~15 pages);
        # low thinking ~8k out. Input ~560 tokens/page + prompt.
        tin = pages * 600 + len(papers) * 3000
        print(f"{len(papers)} PDFs, {pages} pages, ~{tin/1e3:.0f}k input tokens per config")
        total = 0.0
        for model, think in configs:
            tout = len(papers) * (40000 if think in ("dynamic", "high") else 9000)
            c = usd(model, tin, tout)
            total += c
            print(f"  {model:24s} {think:8s} ~${c:6.2f}")
        print(f"  total ~${total:.2f} (upper-ish; cached pairs cost nothing)")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("set GEMINI_API_KEY first"); return 1
    out = Path(a.out); cache = out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    print(f"extraction prompt {E.PROMPT_VERSION}; {len(papers)} PDFs x {len(configs)} configs; "
          f"answers cached under {cache}")
    gt = {p.name: (load_gt(g) if (g := gt_for(p, Path(a.gt_dir))) else []) for p in papers}

    cells: list[Cell] = []
    rows_by: dict[tuple[str, str], list] = {}
    for model, think in configs:
        key = f"{model}:{think}"
        for p in papers:
            c = Cell(config=key, paper=p.name, gt_rows=len(gt[p.name]))
            try:
                ext, secs, cached = extract_cached(p, model, think, cache, api_key)
            except E.GeminiHTTPError as exc:
                c.status = f"error {str(exc)[:120]}"
                cells.append(c)
                print(f"{key:34s} {p.name[:40]:40s} {c.status}")
                if getattr(exc, "quota", False):
                    print("Gemini refused for budget reasons — stopping."); break
                continue
            c.seconds = round(secs, 1)
            if ext is None:
                c.status = "no response"; cells.append(c); continue
            c.status = ext.doc_status + (" (cached)" if cached else "")
            c.tokens_in, c.tokens_out, c.tokens_thinking = ext.tokens_in, ext.tokens_out, ext.tokens_thinking
            if ext.doc_status == "ok":
                E.verify_against_text(ext, E.pdf_page_texts(p.read_bytes()))
                rows = E.to_rows(ext, p.name, "ab")
                rows_by[(key, p.name)] = rows
                c.rows = len(rows)
                c.flagged = sum(1 for r in rows if r.status != "ok")
                routed = [r for r in rows if (getattr(r, "process_type", "") or "").strip()]
                c.rows_with_route = len(routed)
                c.routes_grounded = sum(1 for r in routed
                                        if getattr(r, "process_status", "") in GROUNDED)
                rn = [(row_nums(r), _words(r.property_name)) for r in rows]
                c.gt_matched = sum(1 for g in gt[p.name]
                                   if any(matches(g["nums"], g["words"], n, w) for n, w in rn))
                c.rows_matching_gt = sum(1 for n, w in rn
                                         if any(matches(g["nums"], g["words"], n, w) for g in gt[p.name]))
            cells.append(c)
            print(f"{key:34s} {p.name[:40]:40s} {c.status:22s} rows {c.rows:4d}  "
                  f"GT {c.gt_matched}/{c.gt_rows}  ${usd(model, c.tokens_in, c.tokens_out):.3f}")

    # agreement with the first config
    base = f"{configs[0][0]}:{configs[0][1]}"
    agree = {}
    for model, think in configs:
        key = f"{model}:{think}"
        hit = tot = 0
        for p in papers:
            b = rows_by.get((base, p.name)) or []
            o = rows_by.get((key, p.name)) or []
            on = [(row_nums(r), _words(r.property_name)) for r in o]
            tot += len(b)
            hit += sum(1 for r in b if any(matches(row_nums(r), _words(r.property_name), n, w) for n, w in on))
        agree[key] = (hit / tot) if tot else None

    lines = ["# Gemini cost A/B on the gold set", "",
             f"{len(papers)} PDFs; GT rows = material properties only; match = number within 1 % + a shared "
             f"property word. Cost at list price (USD per M in/out): "
             + ", ".join(f"{m} {price(m)[0]:g}/{price(m)[1]:g}" for m, _ in configs) + ".", "",
             f"Extraction prompt {E.PROMPT_VERSION}. Route = the row carries a process type; grounded = the "
             "quote naming the route and every number in its conditions are in the PDF text.", "",
             "| config | PDFs ok | $ / PDF | tokens in / out / thinking per PDF | rows / PDF | flagged | "
             f"GT recall | precision vs GT | agrees with {base} | rows with a route | routes grounded |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for model, think in configs:
        key = f"{model}:{think}"
        cs = [c for c in cells if c.config == key]
        ok = [c for c in cs if c.status.startswith("ok")]
        n = max(1, len(cs))
        cost = sum(usd(model, c.tokens_in, c.tokens_out) for c in cs)
        rows = sum(c.rows for c in ok)
        gtr = sum(c.gt_rows for c in ok); gtm = sum(c.gt_matched for c in ok)
        prec = (sum(c.rows_matching_gt for c in ok) / rows) if rows else None
        summary[key] = {"pdfs": len(cs), "ok": len(ok), "usd": round(cost, 4), "usd_per_pdf": round(cost / n, 4),
                        "tokens_in": sum(c.tokens_in for c in cs), "tokens_out": sum(c.tokens_out for c in cs),
                        "tokens_thinking": sum(c.tokens_thinking for c in cs), "rows": rows,
                        "flagged": sum(c.flagged for c in ok), "gt_recall": (gtm / gtr) if gtr else None,
                        "precision": prec, "agreement": agree.get(key),
                        "rows_with_route": sum(c.rows_with_route for c in ok),
                        "routes_grounded": sum(c.routes_grounded for c in ok),
                        "prompt_version": E.PROMPT_VERSION}
        s = summary[key]
        fmt = lambda v: "–" if v is None else f"{v:.2f}"
        lines.append(f"| {key} | {len(ok)}/{len(cs)} | ${s['usd_per_pdf']:.3f} | "
                     f"{s['tokens_in']//n/1e3:.0f}k / {s['tokens_out']//n/1e3:.0f}k / {s['tokens_thinking']//n/1e3:.0f}k | "
                     f"{rows/max(1,len(ok)):.0f} | {(s['flagged']/rows if rows else 0):.0%} | {fmt(s['gt_recall'])} | "
                     f"{fmt(prec)} | {fmt(agree.get(key))} | "
                     f"{(s['rows_with_route']/rows if rows else 0):.0%} | "
                     f"{(s['routes_grounded']/s['rows_with_route'] if s['rows_with_route'] else 0):.0%} |")
    lines += ["", pick_line(summary)]
    lines += ["", "Per paper:", "", "| config | paper | status | rows | GT matched / rows | $ |", "|---|---|---|---|---|---|"]
    for c in cells:
        m = c.config.split(":")[0]
        lines.append(f"| {c.config} | {c.paper} | {c.status} | {c.rows} | {c.gt_matched}/{c.gt_rows} | "
                     f"${usd(m, c.tokens_in, c.tokens_out):.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"configs": summary,
                                                  "cells": [dataclasses.asdict(c) for c in cells]}, indent=1),
                                      encoding="utf-8")
    print("\n" + "\n".join(lines[:10 + len(configs)]))
    print(f"\nwritten: {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
