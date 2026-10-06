"""Audit sheets and their score (fix plan of 6 Oct 2026, phase 7.3 and 7.7).

    python audit.py sample --out audit_20261007          # draw the sample, write the sheets
    python audit.py score audit_20261007                 # after both reviewers filled theirs in

sample (from the database DATABASE_URL / DB_* point at):
  * --ok rows (400) with status 'ok', stratified by evidence_level: each
    stratum gets a share proportional to its size, at least --min-stratum
    (20) where it has that many rows;
  * --flagged rows (100) not 'ok' (rejected excluded), stratified by status;
  * --figures rows (100) with origin 'figure' (7.7: read off a plot, checked
    against the crop named by figure_id);
  * --overlap rows (50) of the ok + flagged sample go to both reviewers, the
    rest alternate, so each sheet has about half the work plus the overlap.
Written: reviewer_A.csv, reviewer_B.csv (open in Excel; fill `verdict` and
`note`), key.csv (sample id -> table, row address, stratum), manifest.json
(population size of every stratum, seed, verifier version).

verdict, one of:
  correct          value, unit, property, material and condition all as the source says
  wrong_value      the number differs from the source
  wrong_unit       the number is right, the unit is not
  wrong_property   the number belongs to another property (binding)
  wrong_material   ... to another material or grade (binding)
  wrong_condition  ... to another test condition / temperature (binding)
  not_in_source    nothing like it in the cited source
  unsure           cannot tell (left out of the precision)

score: per stratum precision with a Wilson 95 % interval; the precision of
all 'ok' rows weighted by stratum size, with a stratified normal interval;
the share of flagged rows that were in fact correct (false rejections); the
figure rows' accuracy; error types (the binding share feeds the phase 8
decision); Cohen's kappa on the overlap (correct vs not), with the rows the
reviewers disagree on. Written to score.json and printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

VERDICTS = ("correct", "wrong_value", "wrong_unit", "wrong_property", "wrong_material",
            "wrong_condition", "not_in_source", "unsure")
BINDING = ("wrong_property", "wrong_material", "wrong_condition")
SHEET_COLS = ("sample_id", "kind", "source_pdf", "page", "material", "property", "value_raw", "unit",
              "test_condition", "source_quote", "status", "flag_reason", "evidence_level", "figure_id",
              "verdict", "note")


# ---------------------------------------------------------------------------
# pure parts (tests/test_audit.py)
# ---------------------------------------------------------------------------

def allocate(sizes: dict[str, int], total: int, min_per: int = 20) -> dict[str, int]:
    """Sample size per stratum: proportional to its size, at least `min_per`
    (or all of it when smaller), never more than it has, summing to at most
    `total` (exactly, when the population allows)."""
    sizes = {k: int(v) for k, v in sizes.items() if v > 0}
    pop = sum(sizes.values())
    if pop == 0 or total <= 0:
        return {k: 0 for k in sizes}
    if pop <= total:
        return dict(sizes)
    floors = {k: min(min_per, v) for k, v in sizes.items()}
    if sum(floors.values()) >= total:                 # too many strata for the floor: plain proportion
        floors = {k: 0 for k in sizes}
    alloc = dict(floors)
    left = total - sum(alloc.values())
    room = {k: sizes[k] - alloc[k] for k in sizes}
    while left > 0 and any(room.values()):
        open_ = {k: sizes[k] for k in sizes if room[k] > 0}
        weight = sum(open_.values())
        share = {k: left * v / weight for k, v in open_.items()}
        step = {k: min(room[k], int(share[k])) for k in open_}
        if not any(step.values()):                     # largest remainder for the last few
            for k in sorted(open_, key=lambda k: -(share[k] - int(share[k]))):
                if left == 0:
                    break
                step[k] = 1
                left -= 1
                alloc[k] += 1
                room[k] -= 1
            continue
        for k, n in step.items():
            alloc[k] += n
            room[k] -= n
            left -= n
    return alloc


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def stratified(estimates: dict[str, tuple[int, int]], sizes: dict[str, int], z: float = 1.96) -> dict:
    """Weighted precision over strata: estimates = {stratum: (correct, judged)}."""
    pop = sum(sizes.get(s, 0) for s, (_, n) in estimates.items() if n)
    if pop == 0:
        return {"precision": None, "low": None, "high": None}
    p_hat = var = 0.0
    for s, (k, n) in estimates.items():
        if not n:
            continue
        w = sizes.get(s, 0) / pop
        p = k / n
        p_hat += w * p
        fpc = max(0.0, 1 - n / sizes[s]) if sizes.get(s) else 1.0
        var += w * w * p * (1 - p) / n * fpc
    h = z * math.sqrt(var)
    return {"precision": round(p_hat, 4), "low": round(max(0.0, p_hat - h), 4),
            "high": round(min(1.0, p_hat + h), 4)}


def kappa(pairs: list[tuple[bool, bool]]) -> Optional[float]:
    """Cohen's kappa for two raters' binary labels."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def assign(ids: list[str], overlap: int, rng: random.Random) -> tuple[list[str], list[str], set]:
    """(sheet A ids, sheet B ids, overlap ids)."""
    ids = list(ids)
    rng.shuffle(ids)
    both = set(ids[:overlap])
    a, b = [], []
    for i, x in enumerate(ids[overlap:]):
        (a if i % 2 == 0 else b).append(x)
    a += sorted(both)
    b += sorted(both)
    return a, b, both


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------

def outside_population(conn) -> dict:
    """Rows the sample cannot reach: no source_sha1 (rows from before the
    pipeline's provenance columns). The precision speaks for the rest."""
    import reverify
    out = {}
    for t in reverify.TABLES:
        have = reverify._columns(conn, t)
        if not have:
            continue
        with conn.cursor() as cur:
            cur.execute(f'SELECT count(*) FROM "{t}"' + (" WHERE COALESCE(source_sha1, '') = ''"
                                                          if "source_sha1" in have else ""))
            out[t] = int(cur.fetchone()[0])
    return out


def _rows(conn) -> list[dict]:
    import reverify
    out = []
    for t in reverify.TABLES:
        have = reverify._columns(conn, t)
        for r in reverify.load_rows(conn, t, have):
            r["_table"] = t
            out.append(r)
    return out


def _figure_ids(conn, table: str) -> dict[str, str]:
    import reverify
    have = reverify._columns(conn, table)
    if "figure_id" not in have:
        return {}
    addr = "id::text" if "id" in have else "ctid::text"
    with conn.cursor() as cur:
        cur.execute(f'SELECT {addr}, figure_id FROM "{table}" WHERE COALESCE(figure_id, \'\') <> \'\'')
        return {a: f for a, f in cur.fetchall()}


def draw(rows: list[dict], n_ok: int, n_flagged: int, n_fig: int, min_per: int, seed: int) -> dict:
    rng = random.Random(seed)
    pools: dict[str, dict[str, list]] = {"ok": defaultdict(list), "flagged": defaultdict(list),
                                         "figure": defaultdict(list)}
    for r in rows:
        st = r.get("status") or "ok"
        if (r.get("origin") or "text") == "figure":
            pools["figure"][st].append(r)
        elif st == "ok":
            pools["ok"][r.get("evidence_level") or "(none: before verifier 3)"].append(r)
        elif st != "rejected":
            pools["flagged"][st].append(r)
    picked, sizes = [], {}
    for kind, n in (("ok", n_ok), ("flagged", n_flagged), ("figure", n_fig)):
        pool = pools[kind]
        sz = {s: len(v) for s, v in pool.items()}
        sizes[kind] = sz
        for s, k in allocate(sz, n, min_per if kind != "figure" else 0).items():
            for r in rng.sample(pool[s], k):
                picked.append((kind, s, r))
    return {"picked": picked, "sizes": sizes}


def write_sample(out: Path, drawn: dict, overlap: int, seed: int, figure_ids: dict,
                 outside: Optional[dict] = None) -> dict:
    import extraction as E
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 1)
    key, recs = [], {}
    for i, (kind, stratum, r) in enumerate(drawn["picked"], 1):
        sid = f"{ {'ok': 'K', 'flagged': 'F', 'figure': 'G'}[kind]}{i:04d}"
        key.append({"sample_id": sid, "kind": kind, "stratum": stratum, "table": r["_table"],
                    "row": r["_addr"], "source_sha1": r.get("source_sha1") or ""})
        recs[sid] = {"sample_id": sid, "kind": kind, "source_pdf": r.get("source_pdf") or "",
                     "page": r.get("page") or "", "material": r.get("material_name") or "",
                     "property": r.get("property_name") or "", "value_raw": r.get("value_raw") or "",
                     "unit": r.get("unit") or "", "test_condition": r.get("test_condition") or "",
                     "source_quote": r.get("source_quote") or "", "status": r.get("status") or "",
                     "flag_reason": r.get("flag_reason") or "", "evidence_level": r.get("evidence_level") or "",
                     "figure_id": figure_ids.get((r["_table"], r["_addr"]), ""), "verdict": "", "note": ""}
    text_ids = [k["sample_id"] for k in key if k["kind"] != "figure"]
    fig_ids = [k["sample_id"] for k in key if k["kind"] == "figure"]
    a, b, both = assign(text_ids, overlap, rng)
    fa, fb, _ = assign(fig_ids, 0, rng)
    for name, ids in (("reviewer_A.csv", a + fa), ("reviewer_B.csv", b + fb)):
        with (out / name).open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=SHEET_COLS)
            w.writeheader()
            for sid in sorted(ids):
                w.writerow(recs[sid])
    with (out / "key.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample_id", "kind", "stratum", "table", "row", "source_sha1",
                                           "overlap"])
        w.writeheader()
        for k in key:
            w.writerow({**k, "overlap": k["sample_id"] in both})
    manifest = {"seed": seed, "verifier_version": E.VERIFIER_VERSION, "population": drawn["sizes"],
                "sample": dict(Counter(k["kind"] for k in key)), "overlap": len(both),
                "verdicts": list(VERDICTS),
                "outside_population": outside or {},
                "note": "rows without source_sha1 (outside_population) cannot be sampled; the precision "
                        "describes the rows with provenance only"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def _read(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return {r["sample_id"]: r for r in csv.DictReader(fh)}


def score(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    key = _read(folder / "key.csv")
    sheets = [_read(folder / "reviewer_A.csv"), _read(folder / "reviewer_B.csv")]
    bad = sorted({f"{sid}: {s[sid]['verdict']!r}" for s in sheets for sid in s
                  if s[sid]["verdict"].strip() and s[sid]["verdict"].strip() not in VERDICTS})
    final: dict[str, str] = {}
    pairs, disagree = [], []
    for sid in key:
        vs = [s[sid]["verdict"].strip() for s in sheets if sid in s and s[sid]["verdict"].strip() in VERDICTS]
        if len(vs) == 2:
            if "unsure" not in vs:
                pairs.append((vs[0] == "correct", vs[1] == "correct"))
            if vs[0] != vs[1]:
                disagree.append({"sample_id": sid, "A": vs[0], "B": vs[1]})
            # disagreement: the stricter verdict counts (a row is correct only if both say so), and
            # a definite error beats 'unsure' (else the error would leave the precision)
            definite = [v for v in vs if v not in ("correct", "unsure")]
            final[sid] = vs[0] if vs[0] == vs[1] else (definite[0] if definite
                                                        else next(v for v in vs if v != "correct"))
        elif vs:
            final[sid] = vs[0]
    out: dict = {"judged": len(final), "missing": len(key) - len(final), "invalid_verdicts": bad,
                 "kappa_overlap": kappa(pairs), "overlap_pairs": len(pairs), "disagreements": disagree}
    for kind in ("ok", "flagged", "figure"):
        per: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        errors: Counter = Counter()
        for sid, k in key.items():
            if k["kind"] != kind or sid not in final or final[sid] == "unsure":
                continue
            per[k["stratum"]][1] += 1
            if final[sid] == "correct":
                per[k["stratum"]][0] += 1
            else:
                errors[final[sid]] += 1
        strata = {s: {"correct": c, "judged": n, "precision": round(c / n, 4) if n else None,
                      "wilson95": [round(x, 4) for x in wilson(c, n)]} for s, (c, n) in sorted(per.items())}
        sizes = manifest["population"].get(kind, {})
        res = {"strata": strata, "errors": dict(errors.most_common()),
               "overall": stratified({s: tuple(v) for s, v in per.items()}, sizes)}
        n_err = sum(errors.values())
        res["binding_share_of_errors"] = round(sum(errors[b] for b in BINDING) / n_err, 4) if n_err else None
        out[kind] = res
    (folder / "score.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--ok", type=int, default=400)
    s.add_argument("--flagged", type=int, default=100)
    s.add_argument("--figures", type=int, default=100)
    s.add_argument("--overlap", type=int, default=50)
    s.add_argument("--min-stratum", type=int, default=20)
    s.add_argument("--seed", type=int, default=20261006)
    c = sub.add_parser("score")
    c.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "score":
        out = score(args.folder)
        print(f"judged {out['judged']} (missing {out['missing']}); kappa on the overlap "
              f"{out['kappa_overlap']} over {out['overlap_pairs']} pairs, {len(out['disagreements'])} disagreements")
        for kind, label in (("ok", "precision of 'ok' rows"), ("flagged", "flagged rows that were correct"),
                            ("figure", "figure rows correct")):
            o = out[kind]["overall"]
            if o["precision"] is not None:
                print(f"  {label}: {o['precision']:.1%} (95 % {o['low']:.1%}–{o['high']:.1%}); errors "
                      f"{out[kind]['errors']}; binding share {out[kind]['binding_share_of_errors']}")
        if out["invalid_verdicts"]:
            print("  invalid verdicts:", "; ".join(out["invalid_verdicts"][:10]))
        return 0
    import pg_mirror
    conn = pg_mirror.connect_from_env()
    try:
        rows = _rows(conn)
        outside = outside_population(conn)
        import reverify
        fig = {}
        for t in reverify.TABLES:
            fig.update({(t, a): f for a, f in _figure_ids(conn, t).items()})
    finally:
        conn.close()
    drawn = draw(rows, args.ok, args.flagged, args.figures, args.min_stratum, args.seed)
    m = write_sample(args.out, drawn, args.overlap, args.seed, fig, outside)
    print(f"sample {m['sample']} with {m['overlap']} overlap rows -> {args.out}/reviewer_A.csv, reviewer_B.csv")
    print("population per stratum:", json.dumps(m["population"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
