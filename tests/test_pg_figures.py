"""Postgres figures port (FOLLOWUPS A5): origin-aware v2 dedup index, the
`figures` table backend, store_linked_figure, and the --pg readiness gate —
exercised offline on a fake psycopg connection that records SQL and serves
canned lookups. Lockstep with the SQLite path is asserted structurally."""
from __future__ import annotations

import dataclasses
import re

import pytest

import batch_ingest as bi
import migrate
import pg_mirror


# ---------------------------------------------------------------------------
# Fake psycopg connection: records executed SQL, answers the lookups the
# module makes (information_schema, pg_indexes, figures probes)
# ---------------------------------------------------------------------------

_ALL_COLS = [("id", "bigint")] + [(c, "text") for c in bi._LEGACY_COLS] \
    + [(name, "text") for name, _t in migrate.EXTRA_COLUMNS]


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._sql = ""
        self._params = None
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._sql, self._params = sql, params
        self.conn.executed.append((" ".join(sql.split()), params))

    def fetchone(self):
        sql, p = self._sql, self._params
        if "information_schema.columns" in sql and "column_name = 'id'" in sql:
            return (1,) if any(c == "id" for c, _ in self.conn.tables.get(p[0], [])) else None
        if "pg_indexes" in sql:
            return (1,) if p[0] in self.conn.indexes else None
        if "SELECT 1 FROM figures WHERE figure_id" in sql:
            return (1,) if p[0] in self.conn.known_figures else None
        if "count(*) FROM figures" in sql:
            return (self.conn.figure_count,)
        if "FROM sources" in sql:
            return None
        raise AssertionError(f"unexpected fetchone for: {sql}")

    def fetchall(self):
        sql, p = self._sql, self._params
        if "information_schema.columns" in sql:
            return self.conn.tables.get(p[0], [])
        if "SELECT figure_id FROM figures" in sql:
            return self.conn.done_figures
        if "SELECT DISTINCT material_name" in sql:
            return self.conn.material_rows
        if "SELECT id, section, property_name, unit" in sql or                 "SELECT ctid::text, section, property_name, unit" in sql:
            return getattr(self.conn, "review_targets", [])
        return []


class FakeConn:
    """tables: {name: [(col, type), ...]}; indexes: index names that exist."""

    def __init__(self, tables=None, indexes=(), known_figures=(), figure_count=0,
                 done_figures=(), material_rows=()):
        self.tables = tables if tables is not None else {
            t: list(_ALL_COLS) for t in pg_mirror.TARGET_TABLES}
        self.indexes = set(indexes)
        self.known_figures = set(known_figures)
        self.figure_count = figure_count
        self.done_figures = [(f,) for f in done_figures]
        self.material_rows = list(material_rows)
        self.executed = []
        self.commits = 0

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def sql(self, needle):
        return [s for s, _ in self.executed if needle in s]


@dataclasses.dataclass
class FigStub:
    figure_id: str = "f1" * 8
    source_pdf: str = "p.pdf"
    source_sha1: str = "s" * 40
    page: int = 2
    bbox: tuple = (0, 0, 10, 10)
    caption: str = "Fig. 1 x"
    figure_kind: str = ""
    material_key: str = ""
    image_path: str = ""
    image_sha256: str = "a" * 64
    width_px: int = 100
    height_px: int = 100
    route: str = "raster"
    mining_status: str = "harvested"
    n_values: int = 0
    model: str = ""
    figure_prompt_version: str = "1.0"
    png_bytes: bytes = b"\x89PNG-bytes"


# ---------------------------------------------------------------------------
# Lockstep with the SQLite path
# ---------------------------------------------------------------------------

def test_figure_backend_stays_in_lockstep_with_sqlite():
    assert pg_mirror._FIGURE_COLS == list(bi._FIGURE_COLS) + ["image_bytes"]
    assert pg_mirror._FIGURE_DONE_STATES == bi._FIGURE_DONE_STATES
    # same columns as migrate.FIGURES_DDL, modulo the bytes column's name
    def cols(ddl):
        body = ddl[ddl.index("(") + 1:ddl.index(");")]
        return {line.split()[0] for line in body.splitlines() if line.strip(", ")}
    sqlite_cols = cols(migrate.FIGURES_DDL)
    pg_cols = cols(pg_mirror.FIGURES_TABLE_DDL)
    assert pg_cols - {"image_bytes"} == sqlite_cols - {"png_bytes"}


def test_dedup_index_v2_is_origin_aware_and_drops_v1():
    assert pg_mirror.dedup_index_name("Polymers") == "ix_polymers_pipeline_dedup2"
    assert pg_mirror._legacy_dedup_index_name("Polymers") == "ix_polymers_pipeline_dedup"
    conn = FakeConn()
    pg_mirror.ensure_schema(conn)
    creates = conn.sql("CREATE UNIQUE INDEX IF NOT EXISTS ix_polymers_pipeline_dedup2")
    assert len(creates) == 1 and "COALESCE(origin, 'text')" in creates[0]
    assert conn.sql("DROP INDEX IF EXISTS ix_polymers_pipeline_dedup")
    assert conn.commits == 1


# ---------------------------------------------------------------------------
# Figures backend
# ---------------------------------------------------------------------------

def test_upsert_figure_stores_bytes_forward_only():
    conn = FakeConn()
    pg_mirror.upsert_figure(conn, FigStub())
    (sql, params), = [(s, p) for s, p in conn.executed if "INSERT INTO figures" in s]
    assert "image_bytes = COALESCE(EXCLUDED.image_bytes, figures.image_bytes)" in sql
    assert "figure_kind = EXCLUDED.figure_kind" in sql
    assert len(params) == len(pg_mirror._FIGURE_COLS)
    assert params[-1] == b"\x89PNG-bytes"          # image_bytes is the last column


def test_figure_image_bytes_fallbacks(tmp_path):
    assert pg_mirror._figure_image_bytes(FigStub()) == b"\x89PNG-bytes"
    p = tmp_path / "f.png"
    p.write_bytes(b"ondisk")
    assert pg_mirror._figure_image_bytes(FigStub(png_bytes=b"", image_path=str(p))) == b"ondisk"
    assert pg_mirror._figure_image_bytes(FigStub(png_bytes=b"", image_path="")) is None
    assert pg_mirror._figure_image_bytes(FigStub(png_bytes=b"", image_path=str(tmp_path / "gone.png"))) is None
    big = b"x" * (pg_mirror.MAX_FIGURE_IMAGE_BYTES + 1)
    assert pg_mirror._figure_image_bytes(FigStub(png_bytes=big)) is None


def test_store_linked_figure_updates_known_and_inserts_new():
    fig = FigStub()
    known = FakeConn(known_figures={fig.figure_id})
    pg_mirror.store_linked_figure(known, fig)
    upd, = known.sql("UPDATE figures SET image_bytes = COALESCE(image_bytes, %s)")
    assert not known.sql("INSERT INTO figures")
    fresh = FakeConn()
    pg_mirror.store_linked_figure(fresh, fig)
    assert fresh.sql("INSERT INTO figures")


def test_figures_done_for_matches_sqlite_state_rule():
    conn = FakeConn(done_figures=("a", "b"))
    assert pg_mirror.figures_done_for(conn, "s" * 40, mine=True) == {"a", "b"}
    (_, params), = [(s, p) for s, p in conn.executed if "SELECT figure_id" in s]
    assert params[1] == list(bi._FIGURE_DONE_STATES)
    conn2 = FakeConn()
    pg_mirror.figures_done_for(conn2, "s" * 40, mine=False)
    (_, params2), = [(s, p) for s, p in conn2.executed if "SELECT figure_id" in s]
    assert params2[1] == list(bi._FIGURE_DONE_STATES) + ["not_mined"]


def test_materials_for_source_dedups_by_material_key():
    row = ("PEKK composite", "PEKK", "Composite", "", "", "PEKK", "carbon", "55%")
    conn = FakeConn(material_rows=[row, row])
    mats = pg_mirror.materials_for_source(conn, "s" * 40)
    # the same material from all three tables collapses to one entry
    assert len(mats) == 1 and mats[0].material_name == "PEKK composite"


# ---------------------------------------------------------------------------
# Readiness gate for --figures / --link-figures with --pg
# ---------------------------------------------------------------------------

def _v2_indexes():
    return {pg_mirror.dedup_index_name(t) for t in pg_mirror.TARGET_TABLES}


def _figures_cols():
    return [("figure_id", "text"), ("image_bytes", "bytea")]


def test_figures_ready_problems():
    bare = FakeConn(tables={t: list(_ALL_COLS) for t in pg_mirror.TARGET_TABLES})
    problems = pg_mirror.figures_ready_problems(bare)
    assert any("figures table" in p for p in problems)
    assert any("dedup index" in p for p in problems)

    ready = FakeConn(
        tables={**{t: list(_ALL_COLS) for t in pg_mirror.TARGET_TABLES},
                "figures": _figures_cols()},
        indexes=_v2_indexes(),
    )
    assert pg_mirror.figures_ready_problems(ready) == []

    # v1-only index does not count as ready
    v1_only = FakeConn(
        tables={**{t: list(_ALL_COLS) for t in pg_mirror.TARGET_TABLES},
                "figures": _figures_cols()},
        indexes={pg_mirror._legacy_dedup_index_name(t) for t in pg_mirror.TARGET_TABLES},
    )
    assert any("v1" in p for p in pg_mirror.figures_ready_problems(v1_only))

    # a resurrected v1 ALONGSIDE v2 still breaks figure inserts -> flagged
    both = FakeConn(
        tables={**{t: list(_ALL_COLS) for t in pg_mirror.TARGET_TABLES},
                "figures": _figures_cols()},
        indexes=_v2_indexes() | {pg_mirror._legacy_dedup_index_name(t)
                                 for t in pg_mirror.TARGET_TABLES},
    )
    assert any("still present" in p for p in pg_mirror.figures_ready_problems(both))

    # a figures table from an earlier schema clone without image_bytes
    old_clone = FakeConn(
        tables={**{t: list(_ALL_COLS) for t in pg_mirror.TARGET_TABLES},
                "figures": [("figure_id", "text")]},
        indexes=_v2_indexes(),
    )
    assert any("image_bytes" in p for p in pg_mirror.figures_ready_problems(old_clone))


def test_promote_guards_on_origin(tmp_path):
    """A pg promote must never bless the figure twin of an approved text row
    (or vice versa) — same origin guard as the SQLite promote."""
    import csv
    p = tmp_path / "review.csv"
    fields = ["table_name", "source_pdf", "material_key", "section",
              "property_name", "test_condition", "value_raw", "origin"]
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerow({"table_name": "Polymers", "source_pdf": "a.pdf",
                    "material_key": "m", "section": "Mechanical",
                    "property_name": "Tensile strength", "test_condition": "",
                    "value_raw": "610", "origin": "figure"})
    conn = FakeConn()
    pg_mirror.promote_review_queue(conn, p)
    # a legacy CSV (no id column) locates rows on the grain, origin included
    (sql, params), = [(s, pr) for s, pr in conn.executed if "SELECT id, section" in s]
    assert "COALESCE(origin,'text')=%s" in sql and 'FROM "Polymers"' in sql
    assert params[-1] == "figure"
    # a pre-figure-phase CSV without an origin column promotes text rows only
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields[:-1])
        w.writeheader()
        w.writerow({"table_name": "Polymers", "source_pdf": "a.pdf",
                    "material_key": "m", "section": "Mechanical",
                    "property_name": "Tensile strength", "test_condition": "",
                    "value_raw": "610"})
    conn2 = FakeConn()
    pg_mirror.promote_review_queue(conn2, p)
    (_, params2), = [(s, pr) for s, pr in conn2.executed if "SELECT id, section" in s]
    assert params2[-1] == "text"


def test_promote_by_id_writes_review_trail(tmp_path):
    """C3 on Postgres: match on id, keep flag_reason, stamp the reviewer."""
    import csv
    p = tmp_path / "review.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["table_name", "id", "reviewed_by"])
        w.writeheader()
        w.writerow({"table_name": "Fibers", "id": "42", "reviewed_by": "pal"})
    conn = FakeConn()
    conn.review_targets = [(42, "Mechanical", "Tensile strength", "MPa")]
    pg_mirror.promote_review_queue(conn, p, reviewer="mathias")
    (sel, sel_p), = [(s, pr) for s, pr in conn.executed if "SELECT id, section" in s]
    assert 'FROM "Fibers" WHERE id = %s' in sel and sel_p == (42,)
    (upd, upd_p), = [(s, pr) for s, pr in conn.executed if s.startswith('UPDATE "Fibers"')]
    assert "flag_reason" not in upd
    assert upd_p[0] == "promote" and upd_p[1] == "pal" and upd_p[-2] == "ok" and upd_p[-1] == 42


def test_promote_without_id_column_uses_a_guarded_ctid(tmp_path):
    """The team's shared tables have no id column: the export addresses rows
    by ctid, and --promote only uses a ctid whose row still has the CSV's
    source_sha1 / property_name / value_raw (a ctid moves on update)."""
    import csv
    no_id = [c for c in _ALL_COLS if c[0] != "id"]
    conn = FakeConn(tables={t: list(no_id) for t in pg_mirror.TARGET_TABLES})
    pg_mirror.export_review_queue(conn, tmp_path / "out.csv")
    assert all("ctid::text AS id" in s for s in conn.sql("SELECT ") if "NOT IN ('ok'" in s)
    p = tmp_path / "review.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["table_name", "id", "source_sha1", "property_name",
                                           "value_raw", "review_action"])
        w.writeheader()
        w.writerow({"table_name": "Fibers", "id": "(3,7)", "source_sha1": "s" * 40,
                    "property_name": "Tensile strength", "value_raw": "4900", "review_action": "reject"})
    conn.review_targets = [("(3,7)", "Mechanical", "Tensile strength", "MPa")]
    pg_mirror.promote_review_queue(conn, p, reviewer="mathias")
    (sel, sel_p), = [(s, pr) for s, pr in conn.executed if "SELECT ctid::text, section" in s]
    # the whole dedup grain + origin guards the ctid (a ctid can pass to a sibling row)
    assert "WHERE ctid = %s::tid" in sel and "COALESCE(source_sha1,'')=%s" in sel
    assert "COALESCE(material_key,'')=%s" in sel and "COALESCE(origin,'text')=%s" in sel
    assert sel_p[:8] == ("(3,7)", "s" * 40, "", "", "Tensile strength", "", "4900", "text")
    (upd, upd_p), = [(s, pr) for s, pr in conn.executed if s.startswith('UPDATE "Fibers"')]
    assert upd.endswith("WHERE ctid = %s::tid") and upd_p[-1] == "(3,7)" and "rejected" in upd_p
