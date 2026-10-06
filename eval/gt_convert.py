"""Convert the hand-made gold files in GT/ for the eval harness, with an
integer PDF page and a quote for every value (fix plan of 6 Oct 2026, 7.4).

    python -m eval.gt_convert                  # GT/*.csv|xlsx + Papers/*.pdf -> eval/gold_gt/
    python -m eval --gold-dir eval/gold_gt --gold-check

GT rows carry `page_no` as printed in the journal ("p.238 (Table 2)", "p.9
(§2.2)"), not the PDF page, and no quotation, so they can score values but
not evidence or binding (D2). For each value this finds the PDF page whose
text holds the number on digit boundaries AND the most words of the property
name in the same or the neighbouring line; the quote is that line with its
neighbours, as printed. The outcome per value is recorded:

  located     one best page and line
  ambiguous   several equally good places (candidates listed; a person picks)
  in_figure   not in the text, and the gold cites a figure ("p.7 (Fig 4)"):
              a value read off a plot — a case for the figure-mining eval
  not_found   the number is not in the PDF text (a scanned table, a value
              computed by the gold author, a typo)
  not_numeric the gold value is text or a ratio — kept, unscored

The PDF is matched to the GT file by name (dots, underscores and a "-main"
/ "-v2" suffix ignored). Output: eval/gold_gt/<case>.json in the harness's
format (pdf = path relative to eval/gold_gt) plus LOCATE_REPORT.md. Nothing
in GT/ is changed. Ambiguous and not-found values keep `page: null`; fill
them by hand in the JSON and rerun --gold-check.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Optional
from xml.etree import ElementTree as ET

import extraction as E

ROOT = Path(__file__).resolve().parent.parent
GT_DIR = ROOT / "GT"
PDF_DIR = ROOT / "Papers"
OUT_DIR = Path(__file__).resolve().parent / "gold_gt"
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_STOP = {"the", "and", "of", "at", "in", "for", "with", "to", "a", "an", "by", "on", "per"}


def read_xlsx(path: Path) -> list[dict]:
    """First sheet of an .xlsx as dicts (header row = keys); standard library only."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
        root = ET.fromstring(z.read(sheet))
    rows = []
    for r in root.iter(f"{{{_NS['m']}}}row"):
        cells = {}
        for c in r.findall("m:c", _NS):
            ref = re.match(r"([A-Z]+)", c.get("r", "A")).group(1)
            col = 0
            for ch in ref:
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", _NS)
            if c.get("t") == "s" and v is not None:
                val = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
            else:
                val = v.text if v is not None else ""
            cells[col - 1] = val
        if cells:
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    head = [str(h).strip() for h in rows[0]]
    return [dict(zip(head, [str(x) for x in r] + [""] * (len(head) - len(r)))) for r in rows[1:] if any(r)]


def read_gt(path: Path) -> list[dict]:
    if path.suffix.lower() == ".xlsx":
        return read_xlsx(path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _key(name: str) -> str:
    s = re.sub(r"^groundtruth_", "", name.lower())
    s = re.sub(r"\.(csv|xlsx|pdf)$", "", s)
    s = re.sub(r"[-_](main|v\d+)$", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def match_pdf(gt: Path, pdfs: list[Path]) -> Optional[Path]:
    k = _key(gt.name)
    exact = [p for p in pdfs if _key(p.name) == k]
    if exact:
        return exact[0]
    pref = [p for p in pdfs if _key(p.name).startswith(k) or k.startswith(_key(p.name))]
    return pref[0] if len(pref) == 1 else None


def words(text: str) -> set:
    t = re.sub(r"\([^)]*\)", " ", text or "").lower()
    return {w for w in re.findall(r"[a-z]{3,}", t) if w not in _STOP}


def numbers_of(value: str) -> list[str]:
    """The printed numbers of a gold value, as strings to ground."""
    s = (value or "").replace("–", "-").replace("—", "-").replace("−", "-")
    return re.findall(r"\d+(?:[.,]\d+)?", s)


def locate(value: str, prop: str, pages: list[str]) -> dict:
    nums = numbers_of(value)
    if not nums or E.parse_value_raw(value)[0:3] == (None, None, None):
        return {"locate": "not_numeric", "page": None, "quote": "", "candidates": []}
    want = words(prop)
    best: list[tuple[int, int, int, str]] = []
    for pi, raw in enumerate(pages):
        lines = [ln for ln in raw.splitlines()]
        norm = [E._normalize_text(ln) for ln in lines]
        for li, ln in enumerate(norm):
            if not E._grounded(nums[0], [ln]):
                continue
            window = " ".join(norm[max(0, li - 1): li + 2])
            others = sum(1 for n in nums[1:] if E._grounded(n, [window]))
            score = len(want & words(window)) * 10 + others
            quote = " ".join(x.strip() for x in lines[max(0, li - 1): li + 2] if x.strip())
            best.append((score, pi + 1, li, quote))
    if not best:
        return {"locate": "not_found", "page": None, "quote": "", "candidates": []}
    top = max(b[0] for b in best)
    tops = [b for b in best if b[0] == top]
    pages_top = sorted({b[1] for b in tops})
    if len(tops) == 1 or (len(pages_top) == 1 and top > 0 and len(tops) <= 2):
        b = tops[0]
        return {"locate": "located", "page": b[1], "quote": b[3][:400], "candidates": []}
    return {"locate": "ambiguous", "page": None, "quote": "",
            "candidates": [{"page": b[1], "quote": b[3][:200]} for b in tops[:5]]}


def convert(gt: Path, pdf: Path) -> tuple[dict, dict]:
    pages = E.pdf_page_texts(pdf.read_bytes())
    mats: dict[str, dict] = {}
    stats = {"located": 0, "ambiguous": 0, "in_figure": 0, "not_found": 0, "not_numeric": 0}
    for r in read_gt(gt):
        name = (r.get("material_name") or "").strip()
        prop = (r.get("property_name") or "").strip()
        val = str(r.get("value") or "").strip()
        if not (name and prop):
            continue
        num, lo, hi, _q = E.parse_value_raw(val)
        loc = locate(val, prop, pages)
        if loc["locate"] == "not_found" and re.search(r"\bfig", r.get("page_no") or "", re.I):
            loc["locate"] = "in_figure"
        stats[loc["locate"]] += 1
        m = mats.setdefault(name, {"material_name": name, "aliases": [name.lower()],
                                   "section": r.get("section") or "", "properties": []})
        gp: dict[str, Any] = {"property_name": prop,
                              "aliases": sorted({re.sub(r"\s*\([^)]*\)", "", prop).strip().lower(), prop.lower()}),
                              "value_raw": val, "unit": (r.get("unit") or "").strip(), "tolerance_pct": 5,
                              "page": loc["page"], "quote": loc["quote"], "locate": loc["locate"],
                              "page_printed": (r.get("page_no") or "").strip(),
                              "conditions": (r.get("conditions/comments") or "").strip()}
        if num is not None:
            gp["value_num"] = num
        elif lo is not None and hi is not None:
            gp["value_min"], gp["value_max"] = lo, hi
        if loc["candidates"]:
            gp["candidates"] = loc["candidates"]
        m["properties"].append(gp)
    case = {"pdf": str(Path("..") / ".." / "Papers" / pdf.name).replace("\\", "/"),
            "notes": f"Converted from GT/{gt.name} by eval/gt_convert.py (fix plan 7.4); page/quote "
                     f"located automatically where 'locate' says so.",
            "source": f"GT/{gt.name}", "materials": list(mats.values())}
    return case, stats


def main(argv=None) -> int:
    OUT_DIR.mkdir(exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    lines = ["# GT conversion: where each gold value was found\n",
             "| GT file | PDF | values | located | ambiguous | in a figure | not found | not numeric |",
             "|---|---|---|---|---|---|---|---|"]
    total = {"located": 0, "ambiguous": 0, "in_figure": 0, "not_found": 0, "not_numeric": 0}
    for gt in sorted(GT_DIR.glob("GroundTruth_*")):
        if gt.suffix.lower() not in (".csv", ".xlsx"):
            continue
        pdf = match_pdf(gt, pdfs)
        if pdf is None:
            lines.append(f"| {gt.name} | (no PDF matched) | | | | | | |")
            continue
        case, st = convert(gt, pdf)
        out = OUT_DIR / (_key(gt.name) + ".json")
        out.write_text(json.dumps(case, indent=1, ensure_ascii=False), encoding="utf-8")
        for k in total:
            total[k] += st[k]
        n = sum(st.values())
        lines.append(f"| {gt.name} | {pdf.name} | {n} | {st['located']} | {st['ambiguous']} | "
                     f"{st['in_figure']} | {st['not_found']} | {st['not_numeric']} |")
    n = sum(total.values())
    lines.append(f"| **all** | | **{n}** | **{total['located']}** | **{total['ambiguous']}** | "
                 f"**{total['in_figure']}** | **{total['not_found']}** | **{total['not_numeric']}** |")
    lines.append("\nAmbiguous values list their candidate pages in the JSON (`candidates`); set `page` and "
                 "`quote` by hand there. Not-found values are worth a look in the PDF: a scanned table, a "
                 "derived value or a typo in GT/.")
    (OUT_DIR / "LOCATE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
