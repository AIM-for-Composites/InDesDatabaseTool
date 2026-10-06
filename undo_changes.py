"""List and undo changes to material rows (fix plan of 6 Oct 2026, 6.14).

    python undo_changes.py list [filters]
    python undo_changes.py undo [filters]            # dry run: what would be restored
    python undo_changes.py undo [filters] --apply

filters (combine freely; at least one for undo):
    --since 2026-10-07T12:00     changes at or after this time (UTC)
    --until 2026-10-07T18:00     ... before this time
    --kind "reverify v6"         one kind: promote | correct | correct_rejected | reject |
                                 reverify v<N> | undo
    --by NAME                    one reviewer (or reverify.py)

Every review decision (--promote, the Space's Review Queue) and every
reverify.py --apply first copies the row's previous values into row_history
(status, flag_reason, evidence_level, verifier_version, the value columns,
the review trail). Undo restores, for every row the selected changes
touched, the values from BEFORE the earliest of them — so a bad deploy is
rolled back by verifier version or by time. The row is found by its dedup
grain (table, source_sha1, material_key, property_name, test_condition,
value_raw, origin), not by an address. The restore itself is recorded
(kind 'undo', so it can be undone too) and the undone entries are marked.
Rows are never deleted. Postgres (the database DATABASE_URL / DB_* point at).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

import batch_ingest

GRAIN = ("source_sha1", "material_key", "property_name", "test_condition", "value_raw", "origin")


def _filters(args) -> tuple[str, list]:
    where, params = ["undone_at IS NULL"], []
    if args.since:
        where.append("changed_at >= %s::timestamptz")
        params.append(args.since)
    if args.until:
        where.append("changed_at < %s::timestamptz")
        params.append(args.until)
    if args.kind:
        where.append("change_kind = %s")
        params.append(args.kind)
    if args.by:
        where.append("changed_by = %s")
        params.append(args.by)
    return " AND ".join(where), params


def select_changes(conn, where: str, params: list) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute("SELECT id, changed_at, table_name, " + ", ".join(GRAIN)
                    + ", change_kind, changed_by, old_values FROM row_history WHERE " + where
                    + " ORDER BY id", params)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]


def earliest_per_row(changes: list[dict]) -> list[dict]:
    """One entry per row: the earliest selected change (its old values are
    the state before the whole selection)."""
    seen, out = set(), []
    for c in changes:
        k = (c["table_name"], *(c[g] or "" for g in GRAIN))
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def restore(conn, change: dict, by: str) -> int:
    old = change["old_values"]
    old = json.loads(old) if isinstance(old, str) else dict(old or {})
    import pg_mirror
    have = pg_mirror.existing_columns(conn, change["table_name"])
    cols = [c for c in batch_ingest.HISTORY_COLS if c in have and c in old]
    if not cols:
        return 0
    where = " AND ".join(f"COALESCE({g}, '') = %s" if g != "origin" else "COALESCE(origin, 'text') = %s"
                         for g in GRAIN)
    wparams = tuple((change[g] or ("text" if g == "origin" else "")) for g in GRAIN)
    table = change["table_name"]
    with conn.cursor() as cur:
        def execute(sql, p):
            cur.execute(sql, p)
            return cur.rowcount
        batch_ingest.record_history(execute, "%s", lambda t: f'"{t}"', "jsonb_build_object", table,
                                    where, wparams, "undo", by)
        cur.execute(f'UPDATE "{table}" SET ' + ", ".join(f"{c} = %s" for c in cols) + f" WHERE {where}",
                    (*[old[c] for c in cols], *wparams))
        return cur.rowcount


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("list", "undo"))
    ap.add_argument("--since")
    ap.add_argument("--until")
    ap.add_argument("--kind")
    ap.add_argument("--by")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--as", dest="who", default="undo_changes.py", help="recorded as changed_by of the undo")
    args = ap.parse_args(argv)
    if args.cmd == "undo" and not (args.since or args.until or args.kind or args.by):
        print("undo needs at least one filter (--since / --until / --kind / --by)", file=sys.stderr)
        return 2
    import pg_mirror
    conn = pg_mirror.connect_from_env()
    try:
        if not pg_mirror.history_table_exists(conn):
            print("no row_history table: run `python pg_migrate.py --apply` first", file=sys.stderr)
            return 2
        where, params = _filters(args)
        changes = select_changes(conn, where, params)
        rows = earliest_per_row(changes)
        print(f"{len(changes)} change(s) on {len(rows)} row(s)")
        for c in changes[:30]:
            print(f"  {str(c['changed_at'])[:19]}  {c['change_kind']:<16} {c['changed_by'] or '':<16} "
                  f"{c['table_name']}: {c['property_name']} = {c['value_raw']}")
        if args.cmd == "list" or not changes:
            return 0
        if not args.apply:
            print("dry run: --apply restores the values from before the earliest selected change of each row")
            return 0
        restored = sum(restore(conn, c, args.who) for c in rows)
        with conn.cursor() as cur:
            cur.execute("UPDATE row_history SET undone_at = now() WHERE id = ANY(%s)",
                        ([c["id"] for c in changes],))
        conn.commit()
        print(f"restored {restored} row(s); {len(changes)} change(s) marked undone")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
