"""Re-verify stored rows under the current rules, without calling Gemini
(fix plan of 6 Oct 2026, phase 7.1 / 7.2).

    python reverify.py --count                    # 7.1: documents by where their page text comes from
    python reverify.py --report reverify_out      # 7.2: old -> new status of every row, nothing written
    python reverify.py --apply --report reverify_out   # write the new verdicts

Every text row of the material tables (Polymers, Fibers, Composites_materials)
in the database DATABASE_URL / DB_* point at is checked again with
extraction.verify_against_text against its document's page text, taken from

  1. agent_doc_text (the Space keeps the page text of every PDF it reads
     since update "h", 5 Oct 2026), else
  2. a PDF on disk with the same sha1 (--pdf-dir, repeatable; default
     Papers/ and crawl_out/pdfs/), else
  3. nothing: the row keeps its old verdict and its verifier_version stays
     empty — "checked under the old rule" (the plan's default for decision 4;
     a re-download pass would move documents into group 1 or 2).

All rows of one document are checked together, grouped by material, so the
cross-row notes (conflicting values) work as at ingest. Rows a person decided
(review_action set), figure rows and rejected rows are never touched.

--apply writes status, flag_reason, evidence_level, verifier_version and,
where the columns exist, unit_canonical / value_si; the previous values go
to row_history first, so `python undo_changes.py undo --kind "reverify v6"
--apply` puts them back. A row is addressed by
id, or by ctid on the team's tables (no id column), and only while it still
has the same source_sha1, property_name and value_raw. One transaction per
document. Needs the validation columns (python pg_migrate.py --apply).

The report folder gets summary.json (old x new status per table and in all,
the share of 'ok' rows that leave 'ok', new rows by evidence level, the
document counts of 7.1) and changed_rows.csv (every row whose verdict
changes).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import extraction as E

TABLES = ("Polymers", "Fibers", "Composites_materials")
DEFAULT_PDF_DIRS = ("Papers", "crawl_out/pdfs")
ROW_COLS = ("source_sha1", "source_pdf", "material_name", "material_key", "material_class", "section",
            "property_name", "value_raw", "value_num", "value_min", "value_max", "qualifier", "unit",
            "test_condition", "comments", "source_quote", "page", "status", "flag_reason",
            "evidence_level", "verifier_version", "origin", "review_action", "unit_canonical", "value_si",
            "trade_grade", "process_type", "process_name", "process_conditions")
# notes other tools append to flag_reason; a re-verification keeps them
KEPT_NOTES = ("second_reading:",)
NUMERIC = ("value_num", "value_min", "value_max")
DOC_TEXT_CODEC = "zlib-json-v1"


# ---------------------------------------------------------------------------
# pure core (unit-tested in tests/test_reverify.py)
# ---------------------------------------------------------------------------

def _f(v) -> Optional[float]:
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def _i(v) -> Optional[int]:
    try:
        return None if v is None or v == "" else int(float(v))
    except (TypeError, ValueError):
        return None


def skip_reason(row: dict) -> str:
    """Why a row is left alone ('' = re-verify it)."""
    if (row.get("origin") or "text") != "text":
        return "figure row"
    if (row.get("review_action") or "").strip():
        return "decided by a person"
    if (row.get("status") or "") == "rejected":
        return "rejected"
    if not (row.get("source_sha1") or "").strip():
        return "no source_sha1"
    return ""


def reverify_document(rows: list[dict], page_texts: list[str]) -> list[dict]:
    """New verdicts for the rows of one document. Returns one dict per input
    row: {status, flag_reason, evidence_level, verifier_version,
    unit_canonical, value_si}."""
    by_mat: dict[str, E.Material] = {}
    props: list[E.Property] = []
    for r in rows:
        key = r.get("material_key") or r.get("material_name") or ""
        m = by_mat.get(key)
        if m is None:
            # name and grade from the stored key, so extraction.material_key()
            # gives that key back: two grades of one name stay two materials
            # for the cross-row conflict notes, as at ingest
            name, _, grade = key.partition("|")
            m = E.Material(material_name=name or (r.get("material_name") or ""),
                           trade_grade=grade or (r.get("trade_grade") or ""),
                           material_class=r.get("material_class") or "")
            by_mat[key] = m
        p = E.Property(section=r.get("section") or "", property_name=r.get("property_name") or "",
                       value_raw=r.get("value_raw") or "", unit=r.get("unit") or "",
                       value_num=_f(r.get("value_num")), value_min=_f(r.get("value_min")),
                       value_max=_f(r.get("value_max")), qualifier=r.get("qualifier") or "",
                       test_condition=r.get("test_condition") or "", comments=r.get("comments") or "",
                       source_quote=r.get("source_quote") or "", page=_i(r.get("page")),
                       # the stored route stands in for the process_id of the reply
                       process_id="|".join(str(r.get(k) or "") for k in
                                           ("process_type", "process_name", "process_conditions")).strip("|"))
        m.properties.append(p)
        props.append(p)
    E.verify_against_text(E.Extraction(materials=list(by_mat.values())), page_texts)
    out = []
    for r, p in zip(rows, props):
        kept = [x.strip() for x in (r.get("flag_reason") or "").split(";")
                if x.strip().startswith(KEPT_NOTES)]
        out.append({"status": p.status, "flag_reason": "; ".join([x for x in [p.flag_reason] if x] + kept),
                    "evidence_level": p.evidence_level,
                    "verifier_version": p.verifier_version or E.VERIFIER_VERSION,
                    "unit_canonical": p.unit_canonical, "value_si": p.value_si})
    return out


def summarize(changes: Iterable[tuple[str, dict, dict]], doc_counts: dict) -> dict:
    """changes: (table, old row, new verdict) for every re-verified row."""
    cross: dict[str, Counter] = defaultdict(Counter)
    levels: Counter = Counter()
    ok_before = ok_left = n = 0
    for table, old, new in changes:
        o, nw = old.get("status") or "ok", new["status"]
        for t in (table, "all"):
            cross[t][f"{o} -> {nw}"] += 1
        levels[new["evidence_level"] or "?"] += 1
        n += 1
        if o == "ok":
            ok_before += 1
            ok_left += nw != "ok"
    return {"rows_reverified": n, "ok_before": ok_before, "ok_leaving_ok": ok_left,
            "ok_leaving_share": round(ok_left / ok_before, 4) if ok_before else 0.0,
            "status_old_to_new": {t: dict(c.most_common()) for t, c in sorted(cross.items())},
            "evidence_level_new": dict(levels.most_common()), "documents": doc_counts,
            "verifier_version": E.VERIFIER_VERSION}


# ---------------------------------------------------------------------------
# database side
# ---------------------------------------------------------------------------

def _columns(conn, table: str) -> set:
    with conn.cursor() as cur:
        cur.execute("SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = %s", (table,))
        return {r[0] for r in cur.fetchall()}


def load_rows(conn, table: str, have: set, sha1s: Optional[list] = None) -> list[dict]:
    """Rows with a source_sha1 (only those of `sha1s` when given)."""
    if "source_sha1" not in have:
        return []
    addr = "id::text" if "id" in have else "ctid::text"
    sel = [f"{addr} AS _addr"] + [(c if c in have else f"NULL AS {c}") for c in ROW_COLS]
    with conn.cursor() as cur:
        if sha1s is not None:
            cur.execute(f'SELECT {", ".join(sel)} FROM "{table}" WHERE source_sha1 = ANY(%s)', (list(sha1s),))
        else:
            cur.execute(f'SELECT {", ".join(sel)} FROM "{table}" WHERE COALESCE(source_sha1, \'\') <> \'\'')
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]


def stored_texts(conn, sha1s: list[str]) -> dict[str, list[str]]:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('agent_doc_text')")
        if cur.fetchone()[0] is None:
            return {}
        cur.execute("SELECT sha1, codec, pages FROM agent_doc_text WHERE sha1 = ANY(%s)", (list(sha1s),))
        out = {}
        for sha1, codec, blob in cur.fetchall():
            if codec == DOC_TEXT_CODEC:
                out[sha1] = list(json.loads(zlib.decompress(bytes(blob)).decode("ascii")))
        return out


def pdfs_on_disk(dirs: Iterable[str]) -> dict[str, Path]:
    out = {}
    for d in dirs:
        for p in Path(d).glob("*.pdf"):
            out[hashlib.sha1(p.read_bytes()).hexdigest()] = p
    return out


def write_verdict(conn, table: str, have: set, row: dict, new: dict, history: bool = False) -> int:
    """Write one row's new verdict; with `history`, its previous values go to
    row_history first (fix plan 6.14: undo_changes.py --kind 'reverify v<N>')."""
    sets = {k: new[k] for k in ("status", "flag_reason", "evidence_level", "verifier_version",
                                "unit_canonical", "value_si") if k in have}
    import batch_ingest
    where = ("id = %s" if "id" in have else "ctid = %s::tid") + \
        f" AND {batch_ingest.grain_guard('%s')} AND review_action IS NULL"
    params = (row["_addr"], *batch_ingest.grain_values(row))
    with conn.cursor() as cur:
        if history:
            def execute(sql, p):
                cur.execute(sql, p)
                return cur.rowcount
            batch_ingest.record_history(execute, "%s", lambda t: f'"{t}"', "jsonb_build_object", table,
                                        where, params, f"reverify v{new['verifier_version']}",
                                        "reverify.py")
        cur.execute(f'UPDATE "{table}" SET ' + ", ".join(f"{k} = %s" for k in sets) + f" WHERE {where}",
                    (*sets.values(), *params))
        return cur.rowcount


def run(conn, pdf_dirs, apply: bool = False, report: Optional[Path] = None,
        count_only: bool = False, limit_docs: int = 0) -> dict:
    tables = {t: _columns(conn, t) for t in TABLES}
    missing = [c for c in ("verifier_version", "evidence_level", "review_action")
               if any(c not in h for h in tables.values() if h)]
    if apply and missing:
        raise SystemExit(f"--apply needs the validation columns ({', '.join(missing)}): "
                         f"run `python pg_migrate.py --apply` first")
    import pg_mirror
    history = bool(apply) and pg_mirror.history_table_exists(conn)
    rows_by_doc: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    skipped: Counter = Counter()
    for t, have in tables.items():
        for r in load_rows(conn, t, have):
            why = skip_reason(r)
            if why:
                skipped[why] += 1
                continue
            rows_by_doc[r["source_sha1"]].append((t, r))
    docs = sorted(rows_by_doc)
    if limit_docs:
        docs = docs[:limit_docs]
    texts = stored_texts(conn, docs)
    disk = pdfs_on_disk(pdf_dirs) if pdf_dirs else {}
    groups = {"agent_doc_text": 0, "pdf_on_disk": 0, "no_text": 0}
    for s in docs:
        groups["agent_doc_text" if s in texts else "pdf_on_disk" if s in disk else "no_text"] += 1
    doc_counts = {**groups, "documents": len(docs),
                  "rows_without_text": sum(len(rows_by_doc[s]) for s in docs
                                           if s not in texts and s not in disk),
                  "rows_skipped": dict(skipped)}
    if count_only:
        return {"documents": doc_counts}
    changes: list[tuple[str, dict, dict]] = []
    changed_rows: list[dict] = []
    written = 0
    for s in docs:
        pages = texts.get(s)
        if pages is None and s in disk:
            pages = E.pdf_page_texts(disk[s].read_bytes())
        if not pages:
            continue
        items = rows_by_doc[s]
        verdicts = reverify_document([r for _, r in items], pages)
        for (t, r), new in zip(items, verdicts):
            changes.append((t, r, new))
            if (new["status"], new["evidence_level"]) != (r.get("status"), r.get("evidence_level")) \
                    or (r.get("verifier_version") or "") != new["verifier_version"]:
                changed_rows.append({"table": t, "row": r["_addr"], "source_pdf": r.get("source_pdf"),
                                     "material": r.get("material_name"), "property": r.get("property_name"),
                                     "value_raw": r.get("value_raw"), "page": r.get("page"),
                                     "old_status": r.get("status"), "new_status": new["status"],
                                     "old_evidence": r.get("evidence_level"),
                                     "new_evidence": new["evidence_level"],
                                     "new_flag_reason": new["flag_reason"]})
                if apply:
                    written += write_verdict(conn, t, tables[t], r, new, history=history)
        if apply:
            conn.commit()
    out = summarize(changes, doc_counts)
    out["rows_changed"] = len(changed_rows)
    out["rows_written"] = written if apply else 0
    out["applied"] = bool(apply)
    if report:
        report.mkdir(parents=True, exist_ok=True)
        (report / "summary.json").write_text(json.dumps(out, indent=1, default=str))
        with (report / "changed_rows.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(changed_rows[0].keys()) if changed_rows else ["table"])
            w.writeheader()
            w.writerows(changed_rows)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--count", action="store_true", help="only count documents by page-text source (7.1)")
    ap.add_argument("--report", type=Path, default=None, help="folder for summary.json + changed_rows.csv")
    ap.add_argument("--apply", action="store_true", help="write the new verdicts")
    ap.add_argument("--pdf-dir", action="append", default=None,
                    help=f"folder of PDFs to read text from (repeatable; default {', '.join(DEFAULT_PDF_DIRS)})")
    ap.add_argument("--limit-docs", type=int, default=0)
    args = ap.parse_args(argv)
    import pg_mirror
    conn = pg_mirror.connect_from_env()
    try:
        out = run(conn, args.pdf_dir if args.pdf_dir is not None else list(DEFAULT_PDF_DIRS),
                  apply=args.apply, report=args.report, count_only=args.count, limit_docs=args.limit_docs)
    finally:
        conn.close()
    d = out["documents"]
    print(f"documents: {d['documents']:,} — page text from agent_doc_text {d['agent_doc_text']:,}, "
          f"from a PDF on disk {d['pdf_on_disk']:,}, none {d['no_text']:,} "
          f"({d['rows_without_text']:,} rows keep the old verdict); skipped rows: {d['rows_skipped']}")
    if args.count:
        return 0
    print(f"re-verified {out['rows_reverified']:,} rows under verifier {out['verifier_version']}: "
          f"{out['ok_leaving_ok']:,} of {out['ok_before']:,} ok rows leave ok "
          f"({out['ok_leaving_share']:.1%}); {out['rows_changed']:,} rows change"
          + (f"; {out['rows_written']:,} written" if args.apply else " (report only: --apply writes)"))
    for k, v in list(out["status_old_to_new"].get("all", {}).items())[:15]:
        print(f"  {k:40s} {v:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
