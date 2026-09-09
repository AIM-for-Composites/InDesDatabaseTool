"""Figure citation linking for TEXT rows (figure-linking phase).

Ported from the InDeS tool's plot-property mapper (``InDesDatabaseTool``
``page_files/categorized/Backend/mapper5.py``, Tejaswi's "MAP" step) and
adapted to this pipeline's objects:

* mapper5 maps a *property row* to a *figure crop* by fusing four signals in
  descending confidence: (1) an explicit "Fig. N" citation in the row's
  evidence text, (2) page co-location, (3) SciBERT caption similarity,
  (4) token overlap. Here the citation signal is kept as-is (its regexes and
  score constants are reproduced below, one bug fixed), the page + token
  fallback is kept but **off by default**, and the SciBERT signal is dropped
  (no embedder in this pipeline, and the fallback is the low-precision part
  anyway).
* The fix: mapper5's ``_FIG_SEP_RE`` started with ``^``. ``pattern.match(s,
  pos)`` still anchors ``^`` to the start of the whole string, so with a
  non-zero cursor the separator never matched and "Figs. 3 and 4" only ever
  linked figure 3 (CODE_CLEANUP.md, mapper5.py:337). The separator below has
  no anchor; ``match(text, pos)`` already anchors at ``pos``.
* mapper5 stores the crop on the row as ``plot_image_path`` (S3 URL or a
  local path) and the InDeS Space reads ``image_url`` / ``image`` per row
  (``Categorized_Search._load_plot_bytes``: S3 ref first, bytea blob as the
  fallback). This module fills the same two columns, so rows the agent writes
  show their plot in the shared Space exactly like rows the InDeS tool writes.
  S3 configuration uses mapper5's env names (``S3_BUCKET``, ``S3_PREFIX``,
  ``AWS_DEFAULT_REGION``/``AWS_REGION``, ``S3_PUBLIC``); no bucket configured
  = no upload, never an error.

What a link means
-----------------
A link is *grounding evidence*, not a value: the row's ``value`` still comes
from the PDF text and its ``status`` is untouched. ``figure_id`` points at the
harvested figure (``figures`` table), ``figure_ref`` is the citation as
parsed ("Fig. 3(b)"), ``figure_link_score`` / ``figure_link_signals`` carry
mapper5's score and which signals fired, so the paper's figure-linkage
precision/recall can be computed per signal class (citation-only vs fused).

Public API
----------
    parse_figure_refs(text, known_numbers=None) -> [(num, letter|None), ...]
    caption_figure_number(caption) -> int | None
    link_rows_to_figures(rows, figures, page_texts=None, *, allow_fallback=False) -> LinkStats
    attach_images(rows, figures, *, embed=False, upload_s3=True) -> dict[figure_id, url]
    export_figure_links(conn, path) -> int        (SQLite; labelling sheet for linkage P/R)
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re
from typing import Any, Iterable, Optional

log = logging.getLogger("figure_links")

FIGURE_LINK_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Tunables (mapper5 constants, kept so the paper can cite exact values)
# ---------------------------------------------------------------------------

CITATION_BASE_SCORE = 0.90      # mapper5.CITATION_BASE_SCORE
CITATION_PAGE_BONUS = 0.05      # mapper5.CITATION_PAGE_BONUS (same page as the row)
# New here: the citation sits in the page text next to the grounded quote
# rather than inside the quote itself (Gemini's source_quote is a fragment;
# "(Fig. 3)" often closes the same sentence, or opens the next one).
# Weaker than an in-quote citation, and the next sentence weaker still.
NEAR_QUOTE_BASE_SCORE = 0.80      # citation in the quote's own sentence
NEXT_SENTENCE_BASE_SCORE = 0.70   # citation in the sentence right after it
QUOTE_WINDOW_AFTER = 260          # chars scanned when no sentence boundary is found

# Fallback (mapper5 signals 2 + 4 with the no-embedder weights). Off unless
# allow_fallback=True: a same-page + one-shared-token link is exactly the kind
# of low-precision link the linkage metric is meant to catch.
SAME_PAGE_SCORE = 1.00
ADJ_PAGE_SCORE = 0.40           # |dpage| == 1
NEAR_PAGE_SCORE = 0.15          # |dpage| == 2
PAGE_WINDOW = 2
W_PAGE_NOEMBED = 0.40
W_TOKEN_NOEMBED = 0.60
MAP_MIN_SCORE = 0.45            # fallback links below this are dropped

MAX_FIGURE_NUMBER = 60          # sanity cap when the PDF's own figure numbers are unknown
MAX_REFS_PER_ANCHOR = 8         # "Figs. 1, 2, 3 ... " — mapper5 walked 8 items too
PANEL_ROW_BAND_PT = 40          # top-edge band (pt) treated as one row of panels

# ---------------------------------------------------------------------------
# Figure-reference parsing (mapper5 regexes; separator without the '^' bug)
# ---------------------------------------------------------------------------

_FIG_ANCHOR_RE = re.compile(r"\bfig(?:ure)?s?\b\.?", re.IGNORECASE)
_FIG_ITEM_RE = re.compile(
    r"\s*(\d{1,3})\s*(?:\(\s*([a-h])\s*\)|([a-h])(?![a-z0-9]))?", re.IGNORECASE
)
_FIG_SEP_RE = re.compile(r"\s*(?:,|and|&|-|–|—|to)\s*", re.IGNORECASE)
_RANGE_SEP_RE = re.compile(r"\s*(?:-|–|—|to)\s*", re.IGNORECASE)
# A continuation number followed by a decimal / percent / unit is a value,
# not a figure ("Fig. 3, 25.4 MPa"): stop the walk there.
_VALUE_TAIL_RE = re.compile(
    r"\.\d|%|\s*(?:MPa|GPa|kPa|Pa|N/mm|kN|N\b|mm\b|cm\b|m\b|K\b|°|wt|vol|s\b|min\b|h\b|Hz|J\b|W\b|g\b|kg)",
    re.IGNORECASE,
)
# Caption label at the START of the caption block ("Fig. 3.", "Figure 3:",
# "FIG. 3"). Anchored on purpose: a caption that says "... compare Fig. 5"
# must not be indexed as figure 5.
_CAPTION_FIGNUM_RE = re.compile(r"^\s*fig(?:ure)?s?\b\.?\s*(\d{1,3})", re.IGNORECASE)


def caption_figure_number(caption: str) -> Optional[int]:
    """Figure number a harvested caption announces, or None."""
    m = _CAPTION_FIGNUM_RE.match(caption or "")
    return int(m.group(1)) if m else None


def parse_figure_refs(text: str,
                      known_numbers: Optional[Iterable[int]] = None) -> list[tuple[int, Optional[str]]]:
    """Every (figure_number, subplot_letter|None) the text cites, in order,
    deduplicated. Handles 'Fig. 3', 'Figure 3(b)', 'Fig. 3b', 'Figs. 3 and 4',
    'Figs 3, 4', 'Fig. 3-5' (expanded to 3, 4, 5).

    ``known_numbers``: the figure numbers this PDF actually has (from the
    harvested captions). When given, numbers reached *through a separator*
    are only accepted if known ("Fig. 3, 25" cannot become figure 25); the
    number right after the anchor is always kept so the caller can count
    citations of figures the harvest missed.
    """
    if not text:
        return []
    known = set(known_numbers) if known_numbers is not None else None
    refs: list[tuple[int, Optional[str]]] = []
    for anchor in _FIG_ANCHOR_RE.finditer(text):
        cursor = anchor.end()
        prev: Optional[int] = None
        range_sep = False
        for i in range(MAX_REFS_PER_ANCHOR):
            m = _FIG_ITEM_RE.match(text, cursor)
            if not m:
                break
            num = int(m.group(1))
            letter = (m.group(2) or m.group(3) or "").lower() or None
            if i > 0:
                # continuation item: must look like a figure number
                if _VALUE_TAIL_RE.match(text, m.end()):
                    break
                if known is not None and num not in known and not (
                        prev is not None and range_sep and num > prev):
                    break
                if known is None and num > MAX_FIGURE_NUMBER:
                    break
                if range_sep and prev is not None and prev < num <= prev + MAX_REFS_PER_ANCHOR:
                    for k in range(prev + 1, num):
                        if known is None or k in known:
                            refs.append((k, None))
            else:
                if num > MAX_FIGURE_NUMBER and (known is None or num not in known):
                    break
            refs.append((num, letter))
            prev = num
            cursor = m.end()
            sep = _FIG_SEP_RE.match(text, cursor)
            if not sep or not sep.group(0).strip():
                break
            range_sep = bool(_RANGE_SEP_RE.fullmatch(sep.group(0)))
            cursor = sep.end()
    seen: set[tuple[int, Optional[str]]] = set()
    out: list[tuple[int, Optional[str]]] = []
    for r in refs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def format_ref(num: int, letter: Optional[str]) -> str:
    return f"Fig. {num}({letter})" if letter else f"Fig. {num}"


# ---------------------------------------------------------------------------
# Scoring helpers (mapper5)
# ---------------------------------------------------------------------------

def _tokenize(s: str) -> list[str]:
    s = re.sub(r"[^a-z0-9]+", " ", str(s).lower().strip())
    return [t for t in s.split() if len(t) >= 2]


def _token_overlap(a: str, b: str) -> float:
    sa, sb = set(_tokenize(a)), set(_tokenize(b))
    # Two empty token sets are absence of evidence, not a perfect match.
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _sort_reading_order(panel_figs: list) -> None:
    """Sort figures into row-major reading order in place: page, then rows of
    panels (tops within PANEL_ROW_BAND_PT of the row's first panel), then left
    edge — journals letter (a)/(b)/(c) panels in exactly this order. Rows are
    clustered by relative gap, not an absolute grid: panels in one visual row
    jitter by a few points and must never straddle a grid line apart."""
    def key(f: Any) -> tuple:
        bbox = getattr(f, "bbox", None) or (0.0, 0.0, 0.0, 0.0)
        return (getattr(f, "page", None) or 0, float(bbox[1]), float(bbox[0]))

    panel_figs.sort(key=key)
    order: dict[int, tuple] = {}
    row = -1
    row_page: Any = object()
    row_top = 0.0
    for f in panel_figs:
        page, top, left = key(f)
        if page != row_page or top - row_top > PANEL_ROW_BAND_PT:
            row += 1
            row_page, row_top = page, top
        order[id(f)] = (page, row, left)
    panel_figs.sort(key=lambda f: order[id(f)])


def _page_score(pp: Optional[int], pg: Optional[int]) -> float:
    if pp is None or pg is None:
        return 0.0
    d = abs(pp - pg)
    if d == 0:
        return SAME_PAGE_SCORE
    if d == 1:
        return ADJ_PAGE_SCORE
    if d <= PAGE_WINDOW:
        return NEAR_PAGE_SCORE
    return 0.0


_WS_RE = re.compile(r"\s+")
# Abbreviation dots that must not end a sentence. Replaced by a space of the
# same length before sentence splitting (indices stay valid; the anchor regex
# accepts "fig 2" without the dot).
_ABBR_DOT_RE = re.compile(r"\b(?:figs?|figures?|refs?|eqs?|tab|no|vs|cf|approx|et al|e\.g|i\.e)\.", re.IGNORECASE)
_SENT_END_RE = re.compile(r"[.!?;]\s+")


def _squash(s: str) -> str:
    return _WS_RE.sub(" ", (s or "")).strip().lower()


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    t = _ABBR_DOT_RE.sub(lambda m: m.group(0)[:-1] + " ", text)
    spans, start = [], 0
    for m in _SENT_END_RE.finditer(t):
        spans.append((start, m.end()))
        start = m.end()
    if start < len(t):
        spans.append((start, len(t)))
    return spans


def quote_context(page_texts: list[str], page: Optional[int], quote: str) -> Optional[tuple[str, str]]:
    """(sentence containing the grounded quote, the sentence after it) from
    the page text — cited page first, any page as a fallback; None if the
    quote cannot be located. Whitespace- and case-insensitive.

    Only these two sentences are scanned for a citation: a "see Fig. 3" in
    the sentence BEFORE the quote belongs to the previous statement (the
    first version of this pass linked that way and mislinked)."""
    q = _squash(quote)[:60]
    if len(q) < 12 or not page_texts:
        return None
    order: list[int] = []
    if page is not None and 1 <= page <= len(page_texts):
        order.append(page - 1)
    order += [i for i in range(len(page_texts)) if i not in order]
    for idx in order:
        hay = _squash(page_texts[idx])
        pos = hay.find(q)
        if pos < 0:
            continue
        spans = _sentence_spans(hay)
        fixed = _ABBR_DOT_RE.sub(lambda m: m.group(0)[:-1] + " ", hay)
        for i, (s, e) in enumerate(spans):
            if s <= pos < e:
                nxt = fixed[spans[i + 1][0]:spans[i + 1][1]] if i + 1 < len(spans) else ""
                return fixed[s:e], nxt
        return fixed[pos:pos + QUOTE_WINDOW_AFTER], ""
    return None


# ---------------------------------------------------------------------------
# Linking
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class LinkStats:
    rows_seen: int = 0            # text rows considered
    rows_linked: int = 0
    via_citation: int = 0         # citation inside the row's own evidence text
    via_near_quote: int = 0       # citation in the page text next to the quote
    via_fallback: int = 0         # page + token fallback (allow_fallback=True only)
    cited_but_missing: int = 0    # rows citing a figure number the harvest has no figure for
    figures_indexed: int = 0      # harvested figures with a parsable caption number
    linked_figure_ids: list[str] = dataclasses.field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("linked_figure_ids", None)
        return d


def _has_link(row: Any) -> bool:
    return bool(getattr(row, "figure_id", "") or "")


def link_rows_to_figures(rows: list[Any], figures: list[Any],
                         page_texts: Optional[list[str]] = None, *,
                         allow_fallback: bool = False) -> LinkStats:
    """Attach the best figure link to each TEXT row in place.

    Sets ``figure_id``, ``figure_ref``, ``figure_link_score`` and
    ``figure_link_signals`` on linked rows; leaves everything else untouched
    (status in particular). Rows with ``origin != 'text'`` or an existing
    ``figure_id`` are skipped.
    """
    st = LinkStats()
    num_index: dict[int, list[Any]] = {}
    for fig in figures:
        n = caption_figure_number(getattr(fig, "caption", "") or "")
        if n is not None:
            num_index.setdefault(n, []).append(fig)
    st.figures_indexed = sum(len(v) for v in num_index.values())
    for panel_figs in num_index.values():
        # (a)/(b)/(c) rasters share one caption number; reading order lets a
        # cited panel letter pick its own raster below
        _sort_reading_order(panel_figs)
    known = set(num_index)
    linked_ids: list[str] = []

    for row in rows:
        if (getattr(row, "origin", "text") or "text") != "text" or _has_link(row):
            continue
        st.rows_seen += 1
        page = getattr(row, "page", None)
        own_text = " ".join(str(getattr(row, f, "") or "")
                            for f in ("source_quote", "comments", "test_condition"))
        refs = parse_figure_refs(own_text, known if known else None)
        base, signal = CITATION_BASE_SCORE, "figure_citation"
        if not refs and page_texts:
            ctx = quote_context(page_texts, page, getattr(row, "source_quote", "") or "")
            if ctx:
                same_sentence, next_sentence = ctx
                refs = parse_figure_refs(same_sentence, known if known else None)
                base, signal = NEAR_QUOTE_BASE_SCORE, "citation_near_quote"
                if not refs and next_sentence:
                    refs = parse_figure_refs(next_sentence, known if known else None)
                    base, signal = NEXT_SENTENCE_BASE_SCORE, "citation_next_sentence"

        candidates: list[tuple[float, int, int, Any, str, list[str]]] = []
        if refs:
            hit_any = False
            for order, (num, letter) in enumerate(refs):
                figs = num_index.get(num, [])
                if figs:
                    hit_any = True
                panel = False
                if letter and len(figs) > 1:
                    # Panels of one figure share a page; a multi-page bucket is
                    # contaminated ("Figure N (continued)" captions, weak
                    # page's-only-caption pairing). Index within the row's own
                    # page when it has panels, else within the bucket's first
                    # page — never across pages.
                    same_page = [f for f in figs
                                 if page is not None and getattr(f, "page", None) == page]
                    group = same_page if len(same_page) > 1 else \
                        [f for f in figs
                         if getattr(f, "page", None) == getattr(figs[0], "page", None)]
                    idx = ord(letter) - ord("a")
                    if 0 <= idx < len(group):
                        figs = [group[idx]]
                        panel = True
                for fig in figs:
                    score = base
                    signals = [signal] + (["panel_order"] if panel else [])
                    if page is not None and getattr(fig, "page", None) == page:
                        score += CITATION_PAGE_BONUS
                        signals.append("page_confirm")
                    dist = abs((getattr(fig, "page", None) or 0) - (page or 0)) if page else 99
                    candidates.append((min(score, 1.0), -order, -dist, fig,
                                       format_ref(num, letter), signals))
            if not hit_any:
                st.cited_but_missing += 1
        if not candidates and allow_fallback and figures:
            pname = getattr(row, "property_name", "")
            mname = getattr(row, "material_name", "")
            for fig in figures:
                fp = getattr(fig, "page", None)
                pscore = _page_score(page, fp)
                tscore = _token_overlap(f"{pname} {mname}", getattr(fig, "caption", "") or "")
                # Fallback links must stay below the citation band: the schema
                # docs and --figure-link-fallback help promise score < 0.90.
                score = min(W_PAGE_NOEMBED * pscore + W_TOKEN_NOEMBED * tscore,
                            CITATION_BASE_SCORE - 0.01)
                if score < MAP_MIN_SCORE:
                    continue
                signals = []
                if pscore > 0:
                    signals.append("page")
                if tscore > 0:
                    signals.append("tokens")
                n = caption_figure_number(getattr(fig, "caption", "") or "")
                candidates.append((round(score, 4), 0, -(abs((fp or 0) - (page or 0)) if page else 99),
                                   fig, format_ref(n, None) if n is not None else "", signals))
        if not candidates:
            continue
        candidates.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
        score, _o, _d, fig, ref, signals = candidates[0]
        row.figure_id = fig.figure_id
        row.figure_ref = ref
        row.figure_link_score = round(float(score), 4)
        row.figure_link_signals = ", ".join(signals)
        st.rows_linked += 1
        if signals and signals[0] == "figure_citation":
            st.via_citation += 1
        elif signals and signals[0] in ("citation_near_quote", "citation_next_sentence"):
            st.via_near_quote += 1
        else:
            st.via_fallback += 1
        if fig.figure_id not in linked_ids:
            linked_ids.append(fig.figure_id)
    st.linked_figure_ids = linked_ids
    return st


# ---------------------------------------------------------------------------
# Image references: S3 (mapper5 env conventions) and/or embedded bytes
# ---------------------------------------------------------------------------

S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_PREFIX = os.getenv("S3_PREFIX", "plots").strip("/")
S3_REGION = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-2"))
S3_PUBLIC = os.getenv("S3_PUBLIC", "false").lower() in ("1", "true", "yes")

_s3_client: Any = None


def s3_configured() -> bool:
    return bool(S3_BUCKET)


def _s3():
    global _s3_client
    if _s3_client is None:
        import boto3  # optional dependency; only needed when S3_BUCKET is set
        _s3_client = boto3.client("s3", region_name=S3_REGION)
    return _s3_client


def s3_key_for(source_sha1: str, figure_id: str) -> str:
    parts = [p for p in (S3_PREFIX, source_sha1, f"{figure_id}.png") if p]
    return "/".join(parts)


def s3_url_for(key: str) -> str:
    """mapper5.s3_url_for: https URL for a public bucket, s3:// URI otherwise
    (the Space resolves both, see Categorized_Search._s3_bytes)."""
    if S3_PUBLIC:
        return f"https://{S3_BUCKET}.s3.{S3_REGION}.amazonaws.com/{key}"
    return f"s3://{S3_BUCKET}/{key}"


def upload_figure_png(fig: Any, uploader: Any = None) -> str:
    """Upload one harvested figure's PNG; returns its URL ('' if not configured
    or the upload failed — never raises)."""
    if not s3_configured():
        return ""
    data = getattr(fig, "png_bytes", b"") or b""
    if not data:
        try:
            with open(fig.image_path, "rb") as fh:
                data = fh.read()
        except OSError:
            return ""
    key = s3_key_for(fig.source_sha1, fig.figure_id)
    try:
        (uploader or _s3().put_object)(Bucket=S3_BUCKET, Key=key, Body=data,
                                       ContentType="image/png")
    except Exception as exc:  # network / creds / missing boto3
        log.warning("S3 upload failed for %s: %s", key, exc)
        return ""
    return s3_url_for(key)


def attach_images(rows: list[Any], figures: list[Any], *, embed: bool = False,
                  upload_s3: bool = True, uploader: Any = None) -> dict[str, str]:
    """Fill ``image_url`` (S3) and/or ``image`` (PNG bytes) on every linked row.

    Only figures some row links to are uploaded / embedded. Returns
    {figure_id: url} for the uploads that happened.
    """
    by_id = {f.figure_id: f for f in figures}
    urls: dict[str, str] = {}
    for row in rows:
        fid = getattr(row, "figure_id", "") or ""
        fig = by_id.get(fid)
        if fig is None:
            continue
        if upload_s3 and s3_configured() and fid not in urls:
            urls[fid] = upload_figure_png(fig, uploader)
        if urls.get(fid):
            row.image_url = urls[fid]
        if embed:
            data = getattr(fig, "png_bytes", b"") or b""
            if not data:
                try:
                    with open(fig.image_path, "rb") as fh:
                        data = fh.read()
                except OSError:
                    data = b""
            if data:
                row.image = data
    return {k: v for k, v in urls.items() if v}


# ---------------------------------------------------------------------------
# Labelling sheet for the linkage metric (SQLite)
# ---------------------------------------------------------------------------

LINKS_CSV_COLUMNS = [
    "table_name", "row_id", "source_pdf", "material_name", "material_key",
    "property_name", "value_raw", "unit", "page", "source_quote",
    "figure_ref", "figure_link_score", "figure_link_signals", "figure_id",
    "figure_page", "figure_caption", "figure_kind", "image_path",
    "link_correct",   # blank: a reviewer fills yes / no / partial
]


def export_figure_links(conn: Any, path: Any,
                        tables: Iterable[str] = ("Polymers", "Fibers", "Composites_materials"),
                        with_figures_table: bool = True) -> int:
    """Write every linked TEXT row with its figure's caption + PNG path to a CSV
    a reviewer can label (figure-linkage precision). Returns the row count.

    Works on the SQLite mirror and on a psycopg connection (pass
    ``with_figures_table=False`` only for a pg DB from before the figure
    migration): the query has no parameters, so the placeholder style does not
    matter, and only COALESCE / double-quoted identifiers are used.
    """
    import csv
    from pathlib import Path

    n = 0
    with open(Path(path), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(LINKS_CSV_COLUMNS)
        for t in tables:
            fig_cols = ("f.page, f.caption, f.figure_kind, f.image_path" if with_figures_table
                        else "NULL, NULL, NULL, NULL")
            join = f' LEFT JOIN "figures" f ON f.figure_id = r.figure_id' if with_figures_table else ""
            sql = (
                f"SELECT '{t}', r.id, r.source_pdf, r.material_name, r.material_key, "
                f"r.property_name, r.value_raw, r.unit, r.page, r.source_quote, "
                f"r.figure_ref, r.figure_link_score, r.figure_link_signals, r.figure_id, "
                f"{fig_cols} FROM \"{t}\" r{join} "
                f"WHERE COALESCE(r.origin,'text') = 'text' AND r.figure_id IS NOT NULL "
                f"ORDER BY r.source_pdf, r.page, r.id"
            )
            # sqlite3.Connection.execute and psycopg.Connection.execute both
            # return a cursor
            for rec in conn.execute(sql).fetchall():
                w.writerow(list(rec) + [""])
                n += 1
    return n
