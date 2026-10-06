r"""
pg_mirror.py — Postgres backend for batch_ingest.py (the pipeline → HF Space bridge).

Writes pipeline rows into the SAME Postgres database the Hugging Face Space
(aim4composites/MaterialsDatabase) reads, so the site shows pipeline output
with zero Space code changes.

Behavior mirrors the SQLite path in batch_ingest.py exactly:

  * legacy columns (`value`, `unit`, `english`, ...) keep being populated —
    the Space's data_loader.py SELECTs exactly those
  * hardening columns (status, provenance, value_si, ...) are added ONCE by
    ``python pg_migrate.py --apply`` (with CSV backup); this module never
    alters the schema — ``check_schema()`` refuses to ingest until migrated
  * dedup grain = (source_sha1, material_key, section, property_name,
    test_condition, value_raw, origin): SELECT-then-INSERT like SQLite, plus a
    partial unique index as a safety net against double-writers (origin joined
    the grain in the figure-mining port: a text row and a figure row reporting
    the same number must BOTH survive — that agreement is signal)
  * review_queue.csv export and --promote work identically

Config — same env names the Space already uses, read from the environment only:

    DATABASE_URL                     postgresql://user:pass@host:5432/db  (wins if set)
    DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
    DB_SSLMODE                       default "require" (use "prefer" for local test PG)

Usage:
    python pg_migrate.py                 # dry-run: inspect, print planned changes
    python pg_migrate.py --apply         # backup CSVs, add columns/indexes/sources
    python batch_ingest.py --pg --input crawl_out/pdfs
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    import psycopg
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "psycopg is required for the Postgres mirror: pip install 'psycopg[binary]'"
    ) from exc

import batch_ingest as _bi  # single source of truth: columns, row mapping, tables
import extraction
from extraction import PropertyRow
from migrate import EXTRA_COLUMNS

TARGET_TABLES: tuple[str, ...] = tuple(_bi.ALL_TABLES)  # Polymers, Fibers, Composites_materials

_LEGACY_COLS = list(_bi._LEGACY_COLS)
_INSERT_COLS = list(_bi._INSERT_COLS)
_DEDUP_COLS = ("source_sha1", "material_key", "section", "property_name",
               "test_condition", "value_raw")


# ---------------------------------------------------------------------------
# Connection / config
# ---------------------------------------------------------------------------


def config_summary() -> str:
    """Human-readable, password-free description of the target DB."""
    url = os.environ.get("DATABASE_URL")
    if url:
        tail = url.split("@")[-1] if "@" in url else url
        return f"DATABASE_URL → {tail}"
    return (f"{os.environ.get('DB_USER', '?')}@{os.environ.get('DB_HOST', '?')}:"
            f"{os.environ.get('DB_PORT', '5432')}/{os.environ.get('DB_NAME', '?')}")


# Anti-hang hardening: TCP keepalives detect silently dropped connections
# (e.g. NAT idle timeouts between the Space and RDS during long Gemini calls)
# within ~1 minute instead of blocking a cycle forever, and a statement
# timeout bounds any single query. A killed connection raises — run_cycle's
# except-path then marks the run 'crashed' and releases the cycle lock.
_KEEPALIVE_KW = dict(
    keepalives=1,
    keepalives_idle=30,
    keepalives_interval=10,
    keepalives_count=3,
    options="-c statement_timeout=180000",  # 3 min per statement
)


def connect_from_env() -> "psycopg.Connection":
    """Connect using DATABASE_URL or the Space's DB_* env vars. SSL on by default."""
    sslmode = os.environ.get("DB_SSLMODE", "require")
    # PGOPTIONS (Space update "i": the staging cycle sets a search_path this
    # way) is merged into the explicit options: libpq ignores the variable
    # whenever `options` is passed, as it is for the statement timeout.
    extra = {}
    if os.environ.get("PGOPTIONS"):
        extra["options"] = f'{_KEEPALIVE_KW["options"]} {os.environ["PGOPTIONS"]}'
    kw = {**_KEEPALIVE_KW, **extra}
    url = os.environ.get("DATABASE_URL")
    if url:
        return psycopg.connect(url, sslmode=sslmode, connect_timeout=15, **kw)

    missing = [k for k in ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD")
               if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            "Postgres config incomplete — set DATABASE_URL or the missing env "
            f"vars: {', '.join(missing)}"
        )
    return psycopg.connect(
        host=os.environ["DB_HOST"],
        port=int(os.environ.get("DB_PORT", "5432")),
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        sslmode=sslmode,
        connect_timeout=15,
        **kw,
    )


def _q(table: str) -> str:
    """Quote a known table name (defensive: only whitelisted tables)."""
    if table not in TARGET_TABLES and table != "sources":
        raise ValueError(f"unexpected table: {table!r}")
    return f'"{table}"'


# ---------------------------------------------------------------------------
# Schema inspection / migration primitives (invoked by pg_migrate.py)
# ---------------------------------------------------------------------------


def _pg_type(sqlite_type: str) -> str:
    """Map migrate.py's SQLite column types to Postgres types."""
    t = sqlite_type.strip()
    upper = t.upper()
    if upper.startswith("TEXT"):
        return "text" + t[4:]          # keeps e.g. " DEFAULT 'ok'"
    if upper.startswith("REAL"):
        return "double precision" + t[4:]
    if upper.startswith("INTEGER"):
        return "integer" + t[7:]
    if upper.startswith("BLOB"):
        return "bytea" + t[4:]
    raise ValueError(f"unmapped SQLite type: {sqlite_type!r}")


def existing_columns(conn, table: str) -> dict[str, str]:
    """{column_name: data_type} for a table (empty dict if table missing)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema=current_schema() AND table_name=%s "
            "ORDER BY ordinal_position",
            (table,),
        )
        return {r[0]: r[1] for r in cur.fetchall()}


def missing_columns(conn, table: str) -> list[tuple[str, str]]:
    """(name, pg_type) for each hardening column the table doesn't have yet."""
    have = existing_columns(conn, table)
    return [(name, _pg_type(t)) for name, t in EXTRA_COLUMNS if name not in have]


def table_count(conn, table: str) -> int:
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {_q(table)}")
        return cur.fetchone()[0]


def sources_table_exists(conn) -> bool:
    return bool(existing_columns(conn, "sources"))


def dedup_index_name(table: str) -> str:
    # v2: includes origin in the grain (figure-mining port). The v1 index
    # (ix_<t>_pipeline_dedup, no origin) is dropped by ensure_schema — it
    # would reject a figure row that matches a text row on the old grain.
    return f"ix_{table.lower()}_pipeline_dedup2"


def _legacy_dedup_index_name(table: str) -> str:
    return f"ix_{table.lower()}_pipeline_dedup"


def dedup_index_exists(conn, table: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_indexes WHERE schemaname=current_schema() AND indexname=%s",
                    (dedup_index_name(table),))
        return cur.fetchone() is not None


SOURCES_SHA1_INDEX = "ux_sources_pdf_sha1"


def sources_sha1_index_exists(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_indexes WHERE schemaname=current_schema() AND indexname=%s",
                    (SOURCES_SHA1_INDEX,))
        return cur.fetchone() is not None


def ensure_schema(conn) -> dict[str, list[str]]:
    """Apply the additive migration. Returns {table: [columns added]}.

    Only pg_migrate.py should call this (explicit --apply); batch_ingest --pg
    never alters the schema.
    """
    added: dict[str, list[str]] = {}
    with conn.cursor() as cur:
        for table in TARGET_TABLES:
            cols = missing_columns(conn, table)
            for name, pg_type in cols:
                cur.execute(f"ALTER TABLE {_q(table)} ADD COLUMN IF NOT EXISTS {name} {pg_type}")
            added[table] = [name for name, _ in cols]

            # Partial unique index = dedup safety net. Ignores legacy rows
            # (source_sha1 IS NULL), so it can't conflict with InDeS data.
            exprs = ", ".join(f"(COALESCE({c}, ''))" for c in _DEDUP_COLS)
            exprs += ", (COALESCE(origin, 'text'))"
            cur.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS {dedup_index_name(table)} "
                f"ON {_q(table)} ({exprs}) WHERE source_sha1 IS NOT NULL"
            )
            # Retire the origin-less v1 index (kept rows untouched).
            cur.execute(f"DROP INDEX IF EXISTS {_legacy_dedup_index_name(table)}")
            # Re-key rows written before trade_grade joined material_key
            # ('<name>' -> '<name>|<grade>', same rule as
            # extraction.material_key / migrate.backfill_material_key_grade),
            # so a re-ingest dedups against them. Idempotent (skips keys that
            # already contain '|').
            #
            # Row-local expression on purpose: the team's material tables
            # have no `id` column (9 legacy InDeS columns + image/image_url +
            # the hardening columns), and the earlier self-join on id raised
            # UndefinedColumn, which rolled back this whole transaction --
            # ADD COLUMNs included -- at every boot from 15 to 22 Sep 2026.
            grade = "regexp_replace(lower(trim(trade_grade)), '\\s+', ' ', 'g')"
            cur.execute(
                f"UPDATE {_q(table)} SET material_key = material_key || '|' || {grade} "
                f"WHERE source_sha1 IS NOT NULL AND COALESCE(trade_grade,'') <> '' "
                f"  AND COALESCE(material_key,'') <> '' AND material_key NOT LIKE '%|%' "
                f"  AND {grade} <> material_key AND position({grade} IN material_key) = 0"
            )

        # Doc-level bookkeeping table (mirrors the SQLite `sources` table).
        # Identity is the content hash (pdf_sha1), NOT the basename — see
        # batch_ingest.SCHEMA_DDL. Legacy deployments created this table with
        # `pdf_filename text UNIQUE`; the statements below migrate them in
        # place (all idempotent): drop the filename uniqueness, add the sha1
        # uniqueness.
        cur.execute(
            "CREATE TABLE IF NOT EXISTS sources ("
            " id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,"
            " pdf_filename text,"
            " pdf_sha1 text,"
            " ingested_at text,"
            " material_class text,"
            " material_abbreviation text)"
        )
        cur.execute("ALTER TABLE sources DROP CONSTRAINT IF EXISTS sources_pdf_filename_key")
        # Duplicate sha1 rows would block the unique index; keep the earliest.
        cur.execute(
            "DELETE FROM sources s USING sources t "
            "WHERE s.pdf_sha1 = t.pdf_sha1 AND s.id > t.id"
        )
        cur.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS {SOURCES_SHA1_INDEX} "
            "ON sources (pdf_sha1) WHERE pdf_sha1 IS NOT NULL"
        )
        # Unusable extractions per sha1 (mirrors migrate.FAILURES_DDL).
        cur.execute(FAILURES_TABLE_DDL)
        # Previous values of changed rows (mirrors migrate.HISTORY_DDL, 6.14).
        cur.execute(HISTORY_TABLE_DDL)
        cur.execute("ALTER TABLE row_history ADD COLUMN IF NOT EXISTS section text")
        cur.execute("CREATE INDEX IF NOT EXISTS ix_row_history_changed ON row_history (changed_at)")
        cur.execute("CREATE INDEX IF NOT EXISTS ix_row_history_sha1 ON row_history (source_sha1)")
    conn.commit()
    return added


FAILURES_TABLE_DDL = (
    "CREATE TABLE IF NOT EXISTS extraction_failures ("
    " pdf_sha1 text PRIMARY KEY,"
    " pdf_filename text,"
    " reason text,"
    " attempts integer,"
    " finish_reason text,"
    " output_tokens integer,"
    " last_attempt_at text)"
)


def failures_table_exists(conn) -> bool:
    return bool(existing_columns(conn, "extraction_failures"))


HISTORY_TABLE_DDL = (
    "CREATE TABLE IF NOT EXISTS row_history ("
    " id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,"
    " changed_at timestamptz DEFAULT now(),"
    " table_name text, source_sha1 text, material_key text, section text, property_name text,"
    " test_condition text, value_raw text, origin text,"
    " change_kind text, changed_by text, old_values jsonb, undone_at timestamptz)"
)


def history_table_exists(conn) -> bool:
    return bool(existing_columns(conn, "row_history"))


def check_schema(conn) -> None:
    """Raise (with instructions) unless every table has all hardening columns."""
    problems: list[str] = []
    for table in TARGET_TABLES:
        have = existing_columns(conn, table)
        if not have:
            problems.append(f"table {table} is missing")
            continue
        missing = [name for name, _ in EXTRA_COLUMNS if name not in have]
        if missing:
            problems.append(f"{table}: missing {len(missing)} columns ({', '.join(missing[:4])}…)")
    if not sources_table_exists(conn):
        problems.append("sources table is missing")
    elif not sources_sha1_index_exists(conn):
        problems.append("sources is not keyed on pdf_sha1 (legacy pdf_filename key)")
    if not failures_table_exists(conn):
        problems.append("extraction_failures table is missing")
    if problems:
        raise RuntimeError(
            "Postgres schema is not migrated yet — run `python pg_migrate.py` "
            "(dry-run) then `python pg_migrate.py --apply`. Problems: "
            + "; ".join(problems)
        )


def backup_tables_csv(conn, out_dir: Path) -> dict[str, int]:
    """Dump the three material tables + row counts to CSVs. Cheap insurance."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for table in TARGET_TABLES:
        cols = list(existing_columns(conn, table))
        path = out_dir / f"{table}.csv"
        with conn.cursor() as cur, path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            cur.execute(f"SELECT {', '.join(cols)} FROM {_q(table)}")
            n = 0
            while True:
                batch = cur.fetchmany(5000)
                if not batch:
                    break
                writer.writerows(batch)
                n += len(batch)
        counts[table] = n
    return counts


# ---------------------------------------------------------------------------
# Ingest operations — signature-compatible with batch_ingest's SQLite versions
# ---------------------------------------------------------------------------


def seen_sha1(conn, sha1: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM sources WHERE pdf_sha1 = %s LIMIT 1", (sha1,))
        return cur.fetchone() is not None


def record_source(conn, pdf_path: Path, sha1: str,
                  material_class: Optional[str], abbr: Optional[str]) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO sources "
            "(pdf_filename, pdf_sha1, ingested_at, material_class, material_abbreviation) "
            "VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (pdf_sha1) WHERE pdf_sha1 IS NOT NULL DO NOTHING",
            (pdf_path.name, sha1, now, material_class, abbr),
        )


def failed_attempts(conn, sha1: str) -> tuple[int, str]:
    """(attempts, reason) recorded for this PDF; (0, '') when none."""
    with conn.cursor() as cur:
        cur.execute("SELECT attempts, reason FROM extraction_failures WHERE pdf_sha1 = %s",
                    (sha1,))
        r = cur.fetchone()
    return (int(r[0] or 0), r[1] or "") if r else (0, "")


def record_failure(conn, pdf_path: Path, sha1: str, reason: str,
                   finish_reason: str = "", output_tokens: Optional[int] = None) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO extraction_failures (pdf_sha1, pdf_filename, reason, attempts, "
            "finish_reason, output_tokens, last_attempt_at) VALUES (%s, %s, %s, 1, %s, %s, %s) "
            "ON CONFLICT (pdf_sha1) DO UPDATE SET "
            "attempts = extraction_failures.attempts + 1, reason = EXCLUDED.reason, "
            "finish_reason = EXCLUDED.finish_reason, output_tokens = EXCLUDED.output_tokens, "
            "pdf_filename = EXCLUDED.pdf_filename, last_attempt_at = EXCLUDED.last_attempt_at",
            (sha1, pdf_path.name, reason, finish_reason or None, output_tokens, now),
        )


def clear_failure(conn, sha1: str) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM extraction_failures WHERE pdf_sha1 = %s", (sha1,))


def already_inserted(conn, table: str, row: PropertyRow) -> bool:
    """Same dedup grain and NULL semantics as the SQLite version (incl.
    origin — the v2 unique index carries it too, so `--figures --pg` and the
    agent Space's in-cycle figure stage are fully supported)."""
    conds = " AND ".join(f"COALESCE({c}, '') = COALESCE(%s, '')" for c in _DEDUP_COLS)
    conds += " AND COALESCE(origin, 'text') = COALESCE(%s, 'text')"
    # The dedup index is partial (WHERE source_sha1 IS NOT NULL): the planner
    # only uses it when the query repeats that predicate. Without it every
    # insert's check was a sequential scan (17 ms at 229k rows vs 0.02 ms).
    # Same result: a non-empty sha1 can only match a non-NULL source_sha1.
    if row.source_sha1:
        conds = "source_sha1 IS NOT NULL AND " + conds
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT 1 FROM {_q(table)} WHERE {conds} LIMIT 1",
            (row.source_sha1, row.material_key, row.section,
             row.property_name, row.test_condition, row.value_raw,
             row.origin or "text"),
        )
        return cur.fetchone() is not None


def insert_row(conn, table: str, row: PropertyRow) -> None:
    values = [None if v == "" else v for v in _bi._row_values(row)]
    cols = ", ".join(_INSERT_COLS)
    placeholders = ", ".join("%s" for _ in _INSERT_COLS)
    with conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO {_q(table)} ({cols}) VALUES ({placeholders})", values
        )


# ---------------------------------------------------------------------------
# Figure-mining backend (Postgres port of the SQLite figures path)
#
# Mirrors batch_ingest's figure helpers 1:1 so batch_ingest._run_figure_stage
# can use this module as its `db` seam unchanged. One deliberate difference,
# kept in lockstep with the agent Space's vendored copy (which shares this
# database): the crop PNG is stored in the row as `image_bytes` — the Space's
# disk is wiped on every restart, so an on-disk PNG cannot serve its Review
# Queue the way it does locally. (SQLite's `figures` table calls the same
# column `png_bytes`.) image_path is still recorded for parity/debugging.
# ---------------------------------------------------------------------------

# A crop bigger than this is stored without bytes (row + provenance kept;
# image_path only). Rendered crops are capped at 1600 px on the longest side,
# so almost everything lands well under this.
MAX_FIGURE_IMAGE_BYTES = 1_500_000

FIGURES_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS figures (
    figure_id text PRIMARY KEY,
    source_pdf text,
    source_sha1 text,
    page integer,
    bbox text,
    caption text,
    figure_kind text,
    material_key text,
    image_path text,
    image_sha256 text,
    width_px integer,
    height_px integer,
    route text,
    mining_status text,
    n_values integer,
    model text,
    figure_prompt_version text,
    extracted_at text,
    image_bytes bytea
);
CREATE INDEX IF NOT EXISTS ix_figures_source_sha1 ON figures (source_sha1);
"""

_FIGURE_COLS = list(_bi._FIGURE_COLS) + ["image_bytes"]
_FIGURE_DONE_STATES = _bi._FIGURE_DONE_STATES


def has_material_tables(conn) -> bool:
    """True when all three material tables exist (bootstrap has run)."""
    return all(existing_columns(conn, t) for t in TARGET_TABLES)


def figures_table_exists(conn) -> bool:
    return bool(existing_columns(conn, "figures"))


def ensure_figures_table(conn) -> None:
    """Create the figures provenance table (idempotent). Also upgrades a
    figures table created by an earlier schema clone with the image_bytes
    column, so re-pointing DB_NAME never strands the figure stage."""
    with conn.cursor() as cur:
        cur.execute(FIGURES_TABLE_DDL)
        cur.execute("ALTER TABLE figures ADD COLUMN IF NOT EXISTS image_bytes bytea")
    conn.commit()


def _legacy_dedup_index_exists(conn, table: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_indexes WHERE schemaname=current_schema() AND indexname=%s",
                    (_legacy_dedup_index_name(table),))
        return cur.fetchone() is not None


def figures_ready_problems(conn) -> list[str]:
    """Why figure work (--figures / --link-figures) cannot run on this DB yet.
    Empty list = ready. Every piece comes from `python pg_migrate.py --apply`
    (idempotent — re-running it heals all of these): the figures table with
    its image_bytes column, the origin-aware v2 dedup index, and the ABSENCE
    of the origin-less v1 index (v1 would reject a figure row matching a text
    row on the old grain, so a resurrected v1 breaks inserts even with v2)."""
    problems: list[str] = []
    if not figures_table_exists(conn):
        problems.append("figures table is missing")
    elif "image_bytes" not in existing_columns(conn, "figures"):
        problems.append("figures table lacks the image_bytes column")
    unindexed = [t for t in TARGET_TABLES if not dedup_index_exists(conn, t)]
    if unindexed:
        problems.append("origin-aware dedup index (v2) missing on: " + ", ".join(unindexed))
    resurrected = [t for t in TARGET_TABLES if _legacy_dedup_index_exists(conn, t)]
    if resurrected:
        problems.append("origin-less v1 dedup index still present on: " + ", ".join(resurrected))
    return problems


def _figure_image_bytes(fig: Any) -> Optional[bytes]:
    """The crop PNG for DB storage: in-memory bytes when the harvest kept
    them, else read from image_path; None when unavailable or oversized."""
    data = getattr(fig, "png_bytes", b"") or b""
    if not data:
        try:
            path = getattr(fig, "image_path", "") or ""
            if path:
                data = Path(path).read_bytes()
        except OSError:
            return None
    if not data or len(data) > MAX_FIGURE_IMAGE_BYTES:
        return None
    return data


def upsert_figure(conn, fig: Any) -> None:
    """Insert or refresh one harvested figure's provenance row (keyed on
    figure_id, so a re-harvest is idempotent while a later classify/mine pass
    can update kind/status). Same semantics as the SQLite version, plus the
    crop bytes (see the block comment above)."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    vals = {
        "figure_id": fig.figure_id, "source_pdf": fig.source_pdf,
        "source_sha1": fig.source_sha1, "page": fig.page,
        "bbox": json.dumps(list(fig.bbox)), "caption": fig.caption,
        "figure_kind": fig.figure_kind, "material_key": fig.material_key,
        "image_path": fig.image_path, "image_sha256": fig.image_sha256,
        "width_px": fig.width_px, "height_px": fig.height_px,
        "route": fig.route, "mining_status": fig.mining_status,
        "n_values": fig.n_values, "model": fig.model,
        "figure_prompt_version": fig.figure_prompt_version,
        "extracted_at": now, "image_bytes": _figure_image_bytes(fig),
    }
    cols = ", ".join(_FIGURE_COLS)
    ph = ", ".join("%s" for _ in _FIGURE_COLS)
    # image_bytes only ever moves forward: never overwrite stored bytes with
    # NULL on a rerun that no longer has the PNG in memory.
    upd = ", ".join(
        f"{c} = COALESCE(EXCLUDED.{c}, figures.{c})" if c == "image_bytes"
        else f"{c} = EXCLUDED.{c}"
        for c in _FIGURE_COLS if c != "figure_id")
    with conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO figures ({cols}) VALUES ({ph}) "
            f"ON CONFLICT (figure_id) DO UPDATE SET {upd}",
            tuple(vals[c] for c in _FIGURE_COLS),
        )


def figures_recorded_for(conn, sha1: str) -> int:
    """How many figures the `figures` table already holds for this PDF."""
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM figures WHERE source_sha1 = %s", (sha1,))
        return int(cur.fetchone()[0])


def figures_done_for(conn, sha1: str, mine: bool) -> set:
    """figure_ids of this PDF that need no further vision calls."""
    states = _FIGURE_DONE_STATES if mine else _FIGURE_DONE_STATES + ("not_mined",)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT figure_id FROM figures WHERE source_sha1 = %s "
            "AND mining_status = ANY(%s)",
            (sha1, list(states)),
        )
        return {r[0] for r in cur.fetchall()}


def figures_pending_for(conn, sha1: str, mine: bool) -> int:
    """Figures recorded for this PDF that are NOT done (a rerun retries them)."""
    return figures_recorded_for(conn, sha1) - len(figures_done_for(conn, sha1, mine))


def source_status(conn, sha1: str) -> Optional[str]:
    """material_class recorded in `sources` for this PDF ('scanned_no_text'
    marks an image-only PDF the text pass refused — never backfilled)."""
    with conn.cursor() as cur:
        cur.execute("SELECT material_class FROM sources WHERE pdf_sha1 = %s LIMIT 1",
                    (sha1,))
        r = cur.fetchone()
        return r[0] if r else None


def materials_for_source(conn, sha1: str) -> list:
    """Rebuild the text-pass material list of an already-ingested PDF from its
    rows, so the figure stage can run on a PDF whose text pass happened in an
    earlier run (backfill mode). Mirrors the SQLite version."""
    seen: dict = {}
    with conn.cursor() as cur:
        for table in TARGET_TABLES:
            cur.execute(
                f"SELECT DISTINCT material_name, material_abbreviation, material_class, "
                f"trade_grade, manufacturer, matrix, fiber, fiber_volume_fraction "
                f"FROM {_q(table)} WHERE source_sha1 = %s "
                f"AND COALESCE(origin, 'text') = 'text'",
                (sha1,),
            )
            for r in cur.fetchall():
                m = extraction.Material(
                    material_name=r[0] or "", material_abbreviation=r[1] or "",
                    material_class=r[2] or "", trade_grade=r[3] or "",
                    manufacturer=r[4] or "", matrix=r[5] or "", fiber=r[6] or "",
                    fiber_volume_fraction=r[7] or "",
                )
                seen.setdefault(extraction.material_key(m), m)
    return list(seen.values())


def store_linked_figure(conn, fig: Any) -> None:
    """Figure-linking phase: make sure a figure some text row links to has a
    `figures` row and its crop bytes, without disturbing the kind/status a
    --figures run may already have written for it."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM figures WHERE figure_id = %s", (fig.figure_id,))
        if cur.fetchone():
            cur.execute(
                "UPDATE figures SET image_bytes = COALESCE(image_bytes, %s) "
                "WHERE figure_id = %s",
                (_figure_image_bytes(fig), fig.figure_id),
            )
        else:
            upsert_figure(conn, fig)


# --- figure-linking phase: row-level link columns -----------------------------

def _has_id_column(conn, table: str) -> bool:
    """The team's material tables have no `id` column (9 legacy InDeS columns
    + image/image_url + the hardening columns); the pipeline's own SQLite
    tables do. Rows are addressed by ctid where id is absent."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = %s AND column_name = 'id'",
            (table,),
        )
        return cur.fetchone() is not None


def rows_for_link_backfill(conn, table: str, sha1: str) -> list[tuple[Any, PropertyRow]]:
    """(row_id, stub) pairs for the link backfill. row_id is the integer `id`
    where the table has one, else the row's ctid as text (valid until the
    row is updated, which is exactly what update_row_link does next, in the
    same transaction)."""
    data_cols = [c for c in _bi._LINK_BACKFILL_COLS if c != "id"]
    id_expr = "id" if _has_id_column(conn, table) else "ctid::text"
    cols = ", ".join([id_expr] + data_cols)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {cols} FROM {_q(table)} WHERE source_sha1 = %s "
            f"AND COALESCE(origin, 'text') = 'text' AND figure_id IS NULL",
            (sha1,),
        )
        recs = cur.fetchall()
    out: list[tuple[Any, PropertyRow]] = []
    for rec in recs:
        d = dict(zip(["id"] + data_cols, rec))
        row_id = d["id"]
        d["id"] = 0                                   # _stub_row wants an int here
        out.append((row_id, _bi._stub_row(d)[1]))
    return out


def update_row_link(conn, table: str, row_id: Any, row: PropertyRow) -> None:
    where = "id = %s" if isinstance(row_id, int) else "ctid = %s::tid"
    with conn.cursor() as cur:
        cur.execute(
            f"UPDATE {_q(table)} SET figure_id = %s, figure_ref = %s, figure_link_score = %s, "
            f"figure_link_signals = %s, image_url = COALESCE(%s, image_url), "
            f"image = COALESCE(%s, image) WHERE {where}",
            (row.figure_id or None, row.figure_ref or None, row.figure_link_score,
             row.figure_link_signals or None, row.image_url or None, row.image or None, row_id),
        )


def export_review_queue(conn, path: Path) -> int:
    """review_queue.csv = SELECT ... WHERE status != 'ok' across the 3 tables."""
    rows: list[list[Any]] = []
    with conn.cursor() as cur:
        for table in TARGET_TABLES:
            # The team's tables have no id column: the row address is the
            # ctid then (promote checks the row's content before using it).
            select_cols = [("id" if _has_id_column(conn, table) else "ctid::text AS id")
                           if c == "id" else c
                           for c in _bi._REVIEW_COLUMNS if c != "table_name"]
            cur.execute(
                f"SELECT {', '.join(select_cols)} FROM {_q(table)} "
                f"WHERE COALESCE(status, 'ok') NOT IN ('ok', '{_bi.REJECTED_STATUS}')"
            )
            for r in cur.fetchall():
                rows.append([table, *r])

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(_bi._REVIEW_COLUMNS)
        writer.writerows(rows)
    return len(rows)


def promote_review_queue(conn, path: Path, reviewer: str = "") -> int:
    """Apply a reviewed review CSV: the same per-row logic as the SQLite
    version (batch_ingest.apply_review_rows) — match on table_name + id,
    promote / correct / reject, review trail, original flag_reason kept."""
    with path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with conn.cursor() as cur:
        def fetch(sql, params):
            cur.execute(sql, params)
            return cur.fetchall()

        def execute(sql, params):
            cur.execute(sql, params)
            return cur.rowcount

        ids = {t: ("id" if _has_id_column(conn, t) else "ctid") for t in TARGET_TABLES}
        n = _bi.apply_review_rows(rows, fetch, execute, ph="%s",
                                  reviewer=reviewer or _bi._default_reviewer(), quote=_q,
                                  id_col=lambda t: ids.get(t, "id"),
                                  history_json="jsonb_build_object" if history_table_exists(conn) else None)
    conn.commit()
    return n
