"""Apply the 'processing route per property' change (prompt 2.1) to a checkout
of the pipeline (Space or the local pipeline repo). Idempotent-hostile on
purpose: every anchor must match exactly once, or it stops.

usage: python apply_process.py <repo_dir>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def patch(fname, edits):
    p = root / fname
    raw = p.read_bytes()
    crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    for old, new in edits:
        n = s.count(old)
        if n != 1:
            raise SystemExit(f"{fname}: anchor matched {n} times:\n{old[:160]}")
        s = s.replace(old, new)
    if crlf:
        s = s.replace("\n", "\r\n")
    p.write_bytes(s.encode("utf-8"))
    print("patched", fname)


# ---------------------------------------------------------------------------
# extraction.py
# ---------------------------------------------------------------------------

ENUM_BLOCK = '''MATERIAL_CLASS_ENUM = ["Polymer", "Fiber", "Composite"]

# Processing route of the specimen a value was measured on (prompt 2.1). A
# property of a composite depends on how the part was made, so every row
# carries the route (process_type, normalized to this list), its name as
# printed and the processing conditions as printed. "Other" keeps a route the
# list does not cover; the printed name is always stored beside it.
PROCESS_TYPE_ENUM = [
    "Injection molding",
    "Compression molding / hot press",
    "Autoclave",
    "Out-of-autoclave (vacuum bag / oven)",
    "Automated fiber placement / tape laying",
    "Thermoforming / stamp forming",
    "Filament winding",
    "Pultrusion",
    "Extrusion / compounding",
    "Additive manufacturing",
    "Liquid molding (RTM / infusion)",
    "Welding / joining",
    "Fiber spinning",
    "Film / solution casting",
    "Electrospinning",
    "Heat treatment / annealing",
    "Other",
]

# process_status values (grounding of the route, independent of the row's
# value status — the route is context for the value, never a value itself):
#   ''                       no processing route reported for this row
#   'grounded'               the quote naming the route is on the cited page
#                            and every number in the conditions is in the PDF
#   'grounded_off_page'      same, but the quote is on another page
#   'conditions_unverified'  quote found, a number in the conditions is not
#   'ungrounded'             the quote is not in the PDF text
#   'unchecked'              no PDF text was available to check against
PROCESS_STATUS_GROUNDED = ("grounded", "grounded_off_page")
'''

SCHEMA_PROCESS = '''_PROCESS_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "process_id": {"type": "STRING"},
        "process_type": {"type": "STRING", "enum": PROCESS_TYPE_ENUM},
        "process_name": {"type": "STRING"},
        "process_conditions": {"type": "STRING"},
        "source_quote": {"type": "STRING"},
        "page": {"type": "INTEGER"},
    },
    "required": ["process_id", "process_type", "source_quote", "page"],
}

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "processes": {"type": "ARRAY", "items": _PROCESS_SCHEMA},
        "materials": {'''

PROMPT_PROCESS = '''    "- page: the 1-based PDF page number the value appears on.\\n"
    "- process_id: the id of the processing route (see below) by which the "
    "specimen this value was measured on was made; '' if the document does "
    "not say.\\n\\n"
    "PROCESSING ROUTES. Under `processes`, list every distinct manufacturing or "
    "processing route by which the characterized materials or test specimens "
    "were made, as the document states it (materials-and-methods or processing "
    "section of a paper; processing notes of a datasheet). For each route:\\n"
    "- process_id: 'P1', 'P2', ...\\n"
    "- process_type: one of " + " | ".join(PROCESS_TYPE_ENUM) + "\\n"
    "- process_name: the route as the document names it (e.g. 'laser-assisted "
    "automated tape placement with in-situ consolidation')\\n"
    "- process_conditions: the processing parameters EXACTLY as printed, joined "
    "by '; ' (e.g. 'consolidation temperature 385 °C; pressure 1 MPa; hold 20 "
    "min; cooling rate 5 °C/min' — or nozzle temperature, bed temperature, "
    "layer height and print speed for printing; melt and mold temperature for "
    "molding). Only values stated in the document; '' if none are given.\\n"
    "- source_quote: the VERBATIM sentence that names this route.\\n"
    "- page: the 1-based PDF page of that sentence.\\n"
    "The same route run at different settings (two cooling rates, two nozzle "
    "temperatures) is two entries. Then give every property the process_id of "
    "the route its specimen came from. Do NOT guess: when the document does "
    "not state how a material was processed (a vendor datasheet without "
    "processing notes, an as-received fiber or resin, a value quoted from "
    "other literature), leave process_id ''.\\n\\n"
'''

DATACLASS_PROCESS = '''@dataclasses.dataclass
class ProcessRoute:
    """One processing route a document reports (prompt 2.1); properties point
    at it through ``Property.process_id``."""

    process_id: str
    process_type: str = ""
    process_name: str = ""
    process_conditions: str = ""
    source_quote: str = ""
    page: Optional[int] = None
    # filled by verify_against_text(): see PROCESS_TYPE_ENUM's status note
    status: str = ""


@dataclasses.dataclass
class Material:'''

PARSE_PROCESS = '''def _norm_process_type(ptype: Optional[str], name: str = "") -> str:
    """Normalize a model-returned process type (or, failing that, the printed
    route name) to PROCESS_TYPE_ENUM; 'Other' when nothing matches."""
    for cand in ((ptype or "").strip(), (name or "").strip()):
        if not cand:
            continue
        low = cand.lower()
        for canon in PROCESS_TYPE_ENUM:
            if low == canon.lower():
                return canon
        for keys, canon in _PROCESS_SYNONYMS:
            if any(_process_key_in(k, low) for k in keys):
                return canon
    return "Other"


def _process_key_in(key: str, low: str) -> bool:
    """Substring match for word stems; whole-word match for short keys and
    acronyms, so 'oven' does not fire on 'woven' or 'atl' on 'atlas'."""
    if len(key) <= 4:
        return re.search(r"(?<![a-z])" + re.escape(key) + r"(?![a-z])", low) is not None
    return key in low


# Ordered: the first hit wins, so the specific routes come before the generic
# ones ('injection' before 'molding', 'out-of-autoclave' before 'autoclave').
_PROCESS_SYNONYMS: list[tuple[tuple[str, ...], str]] = [
    (("injection",), "Injection molding"),
    (("out-of-autoclave", "out of autoclave", "ooa", "vacuum bag", "vbo", "oven"),
     "Out-of-autoclave (vacuum bag / oven)"),
    (("autoclave",), "Autoclave"),
    (("fiber placement", "fibre placement", "tape placement", "tape laying",
      "tape layup", "afp", "atp", "atl"), "Automated fiber placement / tape laying"),
    (("thermoform", "stamp", "press forming", "diaphragm forming"),
     "Thermoforming / stamp forming"),
    (("filament wind",), "Filament winding"),
    (("pultru",), "Pultrusion"),
    (("additive", "3d print", "3d-print", "fused filament", "fused deposition",
      "fff", "fdm", "material extrusion", "laser sinter", "sls", "powder bed"),
     "Additive manufacturing"),
    (("rtm", "resin transfer", "infusion", "liquid mold", "liquid mould"),
     "Liquid molding (RTM / infusion)"),
    (("weld", "joining", "bonding"), "Welding / joining"),
    (("electrospin",), "Electrospinning"),
    (("spinning", "spun"), "Fiber spinning"),
    (("solution cast", "solvent cast", "film cast", "casting"), "Film / solution casting"),
    (("anneal", "heat treat", "heat-treat"), "Heat treatment / annealing"),
    (("compression", "hot press", "hot-press", "press consolidat", "press mold",
      "press mould"), "Compression molding / hot press"),
    (("extru", "compound"), "Extrusion / compounding"),
]


def _processes_from_json(raw: dict[str, Any]) -> list[ProcessRoute]:
    """The top-level `processes` list as typed routes (absent in pre-2.1
    responses -> []). Entries without an id, or repeating one, are dropped."""
    out: list[ProcessRoute] = []
    seen: set[str] = set()
    for pj in raw.get("processes") or []:
        if not isinstance(pj, dict):
            continue
        pid = str(pj.get("process_id") or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        name = (pj.get("process_name") or "").strip()
        out.append(ProcessRoute(
            process_id=pid,
            process_type=_norm_process_type(pj.get("process_type"), name),
            process_name=name,
            process_conditions=(pj.get("process_conditions") or "").strip(),
            source_quote=(pj.get("source_quote") or "").strip(),
            page=_as_int(pj.get("page")),
        ))
    return out


def _as_float(v: Any) -> Optional[float]:'''

VERIFY_PROCESS = '''            prop.status = status
            prop.flag_reason = "; ".join(reasons)
    verify_processes(extraction, norm_pages)
    return extraction


# How much of the route's quote must be found. Like the value fallback above,
# a leading chunk: PDF text layers break long sentences across lines/columns.
_PROCESS_QUOTE_CHUNK = 40


def verify_processes(extraction: Extraction, norm_pages: list[str]) -> None:
    """Ground each processing route in the PDF text (sets ``route.status``).

    Deterministic, like the value check: the quote that names the route must
    be in the text (cited page first, then anywhere), and every number in
    ``process_conditions`` must occur in the text on digit boundaries. The
    route is context for a value, so a failure here never changes a row's own
    ``status`` — it is recorded in ``process_status`` and the route stays
    attached, visibly unverified, instead of being dropped.
    """
    for route in getattr(extraction, "processes", None) or []:
        if not norm_pages:
            route.status = "unchecked"
            continue
        chunk = (route.source_quote or "")[:_PROCESS_QUOTE_CHUNK]
        if not chunk.strip():
            route.status = "ungrounded"
            continue
        page_idx = (route.page - 1) if route.page else None
        on_page = (page_idx is not None and 0 <= page_idx < len(norm_pages)
                   and _grounded(chunk, [norm_pages[page_idx]]))
        if on_page:
            status = "grounded"
        elif _grounded(chunk, norm_pages):
            status = "grounded_off_page"
        else:
            route.status = "ungrounded"
            continue
        for m in _NUM_RE.finditer(route.process_conditions or ""):
            # Unsigned: in 'cooling rate -5', '5-10 °C/min' or 'min-1' the
            # dash is a typographic choice, not part of what must be found.
            tok = m.group(0).lstrip("+-")
            if tok and not _grounded(tok, norm_pages):
                status = "conditions_unverified"
                break
        route.status = status
'''

patch("extraction.py", [
    ('PROMPT_VERSION = "2.0"', 'PROMPT_VERSION = "2.1"   # 2.1: processing route + conditions per property'),
    ('MATERIAL_CLASS_ENUM = ["Polymer", "Fiber", "Composite"]\n', ENUM_BLOCK),
    ('        "source_quote": {"type": "STRING"},\n        "page": {"type": "INTEGER"},\n    },\n'
     '    "required": ["section", "property_name", "value_raw", "unit", "source_quote", "page"],\n',
     '        "source_quote": {"type": "STRING"},\n        "page": {"type": "INTEGER"},\n'
     '        "process_id": {"type": "STRING"},\n    },\n'
     '    "required": ["section", "property_name", "value_raw", "unit", "source_quote", "page"],\n'),
    ('EXTRACTION_SCHEMA: dict[str, Any] = {\n    "type": "OBJECT",\n    "properties": {\n        "materials": {',
     SCHEMA_PROCESS),
    ('    "- page: the 1-based PDF page number the value appears on.\\n\\n"\n', PROMPT_PROCESS),
    ('    source_quote: str = ""\n    page: Optional[int] = None\n    # filled by verify_against_text() / canonicalization:\n',
     '    source_quote: str = ""\n    page: Optional[int] = None\n'
     '    # id of the ProcessRoute (Extraction.processes) the specimen was made by\n'
     '    process_id: str = ""\n'
     '    # filled by verify_against_text() / canonicalization:\n'),
    ('@dataclasses.dataclass\nclass Material:', DATACLASS_PROCESS),
    ('    doc_status: str = "ok"  # "ok" | "scanned_no_text" | "empty_extraction"\n',
     '    doc_status: str = "ok"  # "ok" | "scanned_no_text" | "empty_extraction"\n'
     '    # processing routes the document reports (prompt 2.1); see ProcessRoute\n'
     '    processes: list["ProcessRoute"] = dataclasses.field(default_factory=list)\n'),
    ('    image_url: str = ""\n    image: bytes = dataclasses.field(default=b"", repr=False, compare=False)\n',
     '    image_url: str = ""\n    image: bytes = dataclasses.field(default=b"", repr=False, compare=False)\n'
     '    # processing route of the specimen (prompt 2.1): normalized type, the\n'
     '    # name and conditions as printed, the quote + page that name the route,\n'
     '    # and how that quote grounded (see PROCESS_TYPE_ENUM\'s status note).\n'
     '    # All empty when the document reports no route for this value.\n'
     '    process_type: str = ""\n'
     '    process_name: str = ""\n'
     '    process_conditions: str = ""\n'
     '    process_quote: str = ""\n'
     '    process_page: Optional[int] = None\n'
     '    process_status: str = ""\n'),
    ('                source_quote=(pj.get("source_quote") or "").strip(),\n                page=_as_int(pj.get("page")),\n            )\n',
     '                source_quote=(pj.get("source_quote") or "").strip(),\n                page=_as_int(pj.get("page")),\n'
     '                process_id=str(pj.get("process_id") or "").strip(),\n            )\n'),
    ('    return Extraction(materials=materials)\n',
     '    return Extraction(materials=materials, processes=_processes_from_json(raw))\n'),
    ('def _as_float(v: Any) -> Optional[float]:', PARSE_PROCESS),
    ('            prop.status = status\n            prop.flag_reason = "; ".join(reasons)\n    return extraction\n',
     VERIFY_PROCESS),
    ('    rows: list[PropertyRow] = []\n    for material in extraction.materials:\n        mclass = classify_material(material)\n',
     '    rows: list[PropertyRow] = []\n'
     '    routes = {r.process_id: r for r in (getattr(extraction, "processes", None) or [])}\n'
     '    for material in extraction.materials:\n        mclass = classify_material(material)\n'),
    ('        for prop in material.properties:\n            rows.append(\n                PropertyRow(\n',
     '        for prop in material.properties:\n'
     '            # an id the document-level list does not define resolves to no route\n'
     '            route = routes.get(getattr(prop, "process_id", "") or "")\n'
     '            rows.append(\n                PropertyRow(\n'),
    ('                    model=extraction.model,\n                    prompt_version=extraction.prompt_version,\n                )\n',
     '                    model=extraction.model,\n                    prompt_version=extraction.prompt_version,\n'
     '                    process_type=route.process_type if route else "",\n'
     '                    process_name=route.process_name if route else "",\n'
     '                    process_conditions=route.process_conditions if route else "",\n'
     '                    process_quote=route.source_quote if route else "",\n'
     '                    process_page=route.page if route else None,\n'
     '                    process_status=route.status if route else "",\n'
     '                )\n'),
])

# ---------------------------------------------------------------------------
# migrate.py  (drives the SQLite ALTERs, the Postgres ALTERs and the insert order)
# ---------------------------------------------------------------------------

patch("migrate.py", [
    ('    ("image_url", "TEXT"),\n    ("image", "BLOB"),\n]\n',
     '    ("image_url", "TEXT"),\n    ("image", "BLOB"),\n'
     '    # Processing route per property (prompt 2.1, additive): how the specimen\n'
     '    # behind a value was made. process_type is normalized to\n'
     '    # extraction.PROCESS_TYPE_ENUM; name / conditions are as printed;\n'
     '    # process_quote + process_page are the sentence that names the route and\n'
     '    # process_status says how that sentence grounded in the PDF text. All\n'
     '    # NULL when the document reports no route (and on every pre-2.1 row).\n'
     '    ("process_type", "TEXT"),\n'
     '    ("process_name", "TEXT"),\n'
     '    ("process_conditions", "TEXT"),\n'
     '    ("process_quote", "TEXT"),\n'
     '    ("process_page", "INTEGER"),\n'
     '    ("process_status", "TEXT"),\n'
     ']\n'),
])

# ---------------------------------------------------------------------------
# batch_ingest.py
# ---------------------------------------------------------------------------

patch("batch_ingest.py", [
    ('        "image_url": row.image_url or None,\n        "image": row.image or None,\n    }\n    return tuple(mapping[c] for c in _INSERT_COLS)\n',
     '        "image_url": row.image_url or None,\n        "image": row.image or None,\n'
     '        # processing route (None when the document reports none for the row)\n'
     '        "process_type": row.process_type or None,\n'
     '        "process_name": row.process_name or None,\n'
     '        "process_conditions": row.process_conditions or None,\n'
     '        "process_quote": row.process_quote or None,\n'
     '        "process_page": row.process_page,\n'
     '        "process_status": row.process_status or None,\n'
     '    }\n    return tuple(mapping[c] for c in _INSERT_COLS)\n'),
    ('    "origin", "figure_id",\n]\n',
     '    "origin", "figure_id",\n'
     '    # processing route of the specimen, so a reviewer sees how it was made\n'
     '    "process_type", "process_conditions", "process_status",\n]\n'),
])
