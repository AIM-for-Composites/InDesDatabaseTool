"""Canary documents: catch a regression before it reaches the database
(fix plan of 6 Oct 2026, item 6.5).

    python -m eval --canary            # re-extract, compare with the stored expectation
    python -m eval --canary-record     # store the current result as the expectation
    python -m eval --canary --canary-margin 0.05

The canaries are the text gold cases in eval/gold (kind != "figure"). For
each one the live extraction + verify_against_text is scored as in the
normal eval, plus the share of rows that come out status 'ok'. The result is
compared with eval/canary_expected.json:

  * the mean property recall may not DROP by more than the margin;
  * the mean value accuracy may not drop by more than the margin;
  * the mean 'ok' share may not MOVE (either way) by more than twice the
    margin — a jump up is as suspicious as a drop (a check that stopped
    flagging) and needs a look before the deploy;
  * no single case may lose more than twice the margin of recall.

Exit 0 when inside the margins, 1 when not, 2 without a key or expectation.
Needs GEMINI_API_KEY and costs one extraction per canary, so it is a manual
gate (deploy step 2; every model or prompt change), not CI. Record a new
expectation only after a reviewed, deliberate change, and commit the file
with the change that explains it.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import extraction as E
from eval import scoring

GOLD_DIR = Path(__file__).parent / "gold"
EXPECTED = Path(__file__).parent / "canary_expected.json"
DEFAULT_MARGIN = 0.05
METRICS = ("prop_recall", "value_accuracy", "ok_share")


def canary_cases() -> list[dict[str, Any]]:
    out = []
    for p in sorted(GOLD_DIR.glob("*.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        if g.get("kind") != "figure" and (GOLD_DIR / g["pdf"]).exists():
            out.append(g)
    return out


def measure(gold: dict[str, Any], ext: E.Extraction) -> dict[str, Any]:
    """Scores of one verified extraction against its gold case."""
    rep = scoring.score_extraction(ext, gold)
    statuses = [p.status for m in ext.materials for p in m.properties]
    return {"pdf": gold["pdf"], "prop_recall": rep["prop_recall"], "value_accuracy": rep["value_accuracy"],
            "ok_share": round(sum(s == "ok" for s in statuses) / len(statuses), 4) if statuses else 0.0,
            "rows": len(statuses), "doc_status": ext.doc_status}


def run(api_key: str, extract: Optional[Callable] = None) -> dict[str, Any]:
    """Extract and verify every canary; returns {"cases": [...], "mean": {...}, meta}."""
    extract = extract or E.extract_from_pdf
    cases = []
    for gold in canary_cases():
        pdf = (GOLD_DIR / gold["pdf"]).read_bytes()
        ext = extract(pdf, gold["pdf"], api_key)
        E.verify_against_text(ext, E.pdf_page_texts(pdf))
        cases.append(measure(gold, ext))
        c = cases[-1]
        print(f"  {c['pdf']}: recall {c['prop_recall']}, value acc {c['value_accuracy']}, "
              f"ok {c['ok_share']} of {c['rows']} rows")
    model = E.text_model() if hasattr(E, "text_model") else E.GEMINI_MODEL
    return {"cases": cases, "mean": _mean(cases), "model": model,
            "prompt_version": E.PROMPT_VERSION,
            "verifier_version": getattr(E, "VERIFIER_VERSION", ""),
            "at": datetime.now(timezone.utc).isoformat()}


def _mean(cases: list[dict[str, Any]]) -> dict[str, float]:
    return {k: round(sum(c[k] for c in cases) / len(cases), 4) if cases else 0.0 for k in METRICS}


def compare(current: dict[str, Any], expected: dict[str, Any],
            margin: float = DEFAULT_MARGIN) -> tuple[bool, list[str]]:
    """(ok, lines): is `current` inside the margins of `expected`?"""
    lines: list[str] = []
    ok = True
    cm, em = current["mean"], expected["mean"]
    for k, limit, both in (("prop_recall", margin, False), ("value_accuracy", margin, False),
                           ("ok_share", 2 * margin, True)):
        d = round(cm.get(k, 0.0) - em.get(k, 0.0), 4)
        bad = (abs(d) > limit) if both else (d < -limit)
        ok &= not bad
        lines.append(f"{'FAIL' if bad else 'ok  '} mean {k}: {em.get(k)} -> {cm.get(k)} ({d:+.4f}; "
                     f"limit {'±' if both else '-'}{limit:g})")
    exp_cases = {c["pdf"]: c for c in expected.get("cases", [])}
    for c in current["cases"]:
        e = exp_cases.get(c["pdf"])
        if e is None:
            lines.append(f"note {c['pdf']}: no expectation recorded (new canary)")
            continue
        d = round(c["prop_recall"] - e["prop_recall"], 4)
        if d < -2 * margin:
            ok = False
            lines.append(f"FAIL {c['pdf']}: recall {e['prop_recall']} -> {c['prop_recall']} ({d:+.4f})")
    missing = set(exp_cases) - {c["pdf"] for c in current["cases"]}
    for pdf in sorted(missing):
        ok = False
        lines.append(f"FAIL {pdf}: expected canary did not run (PDF or gold file gone?)")
    for k in ("model", "prompt_version", "verifier_version"):
        if expected.get(k) and current.get(k) and expected[k] != current[k]:
            lines.append(f"note {k} changed: {expected[k]} -> {current[k]}")
    return ok, lines


def main(record: bool = False, margin: float = DEFAULT_MARGIN, expected_path: Path = EXPECTED) -> int:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is not set: the canary needs live extraction.", file=sys.stderr)
        return 2
    if not record and not expected_path.exists():
        print(f"No expectation at {expected_path}: run `python -m eval --canary-record` first "
              f"(on the version that is live), then commit the file.", file=sys.stderr)
        return 2
    print(f"canary: {len(canary_cases())} documents")
    current = run(api_key)
    if record:
        expected_path.write_text(json.dumps(current, indent=1))
        print(f"expectation recorded in {expected_path} (mean {current['mean']}) — commit it")
        return 0
    ok, lines = compare(current, json.loads(expected_path.read_text()), margin)
    print("\n".join(lines))
    print("CANARY", "PASS" if ok else "FAIL — do not deploy before this is understood")
    return 0 if ok else 1
