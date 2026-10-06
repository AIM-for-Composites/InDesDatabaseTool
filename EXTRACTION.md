# Extraction pipeline (hardening phase)

All extraction logic now lives in **`extraction.py`** — the single source of
truth for the Gemini prompt, schema, grounding, unit normalization,
classification, and dedup keys. `batch_ingest.py` is just the driver + SQLite
mirror. The app repo's `page_files/categorized/page6.py` and
`Backend/Pdf_DataExtraction.py` still hold their own (now-stale) copies; they are
a *different* repo and are flagged for a follow-up sync (see
`FOLLOWUPS.md`).

```
pdf_bytes
  └─ extraction.extract_from_pdf()   PDF → Gemini structured JSON → Extraction
        ├─ scanned/large-PDF handling (PyMuPDF text probe, File API upload)
        └─ value parsing  (value_raw → value_num/min/max/qualifier)
  └─ extraction.verify_against_text()  ground each value in PDF text; set status
        └─ unit normalization (pint) + post-conversion plausibility
  └─ extraction.to_rows()            Extraction → list[PropertyRow]  (materials × properties)
  └─ batch_ingest.insert_row()       insert ALL rows (flagged carry a status)
  └─ batch_ingest.export_review_queue()  review_queue.csv = SELECT WHERE status != 'ok'
```

`PROMPT_VERSION` is currently **`"2.1"`** (2.1 = processing route per property) and is stored on every row. Bump it on
any prompt/schema change.

## Model JSON schema (`EXTRACTION_SCHEMA`)

The model returns the document's **processing routes** once, and a **list of
materials**, each with its own properties; a property points at its route by id:

```jsonc
{
  "processes": [                          // optional; [] when none is stated
    {
      "process_id": "P1",
      "process_type": "<enum>",           // see Processing route below
      "process_name": "string",           // the route as the document names it
      "process_conditions": "string",     // parameters as printed, '; '-joined
      "source_quote": "string",           // verbatim sentence naming the route
      "page": 0
    }
  ],
  "materials": [
    {
      "material_name": "string",
      "material_abbreviation": "string",
      "material_class": "Polymer | Fiber | Composite",   // constrained enum
      "trade_grade": "string",            // '' if absent
      "manufacturer": "string",           // '' if absent
      "matrix": "string",                 // composites; '' otherwise
      "fiber": "string",                  // composites
      "fiber_volume_fraction": "string",  // composites, e.g. '55%'
      "properties": [
        {
          "section": "<enum>",            // see Sections below
          "property_name": "string",
          "value_raw": "string",          // exactly as printed: "≤ -18.0", "100–120"
          "value_num": 0.0,               // single value, else null
          "value_min": 0.0,               // range low, else null
          "value_max": 0.0,               // range high, else null
          "qualifier": "",                // '', '<', '<=', '>', '>=', '~', '±'
          "unit": "string",
          "test_condition": "string",
          "comments": "string",
          "source_quote": "string",       // verbatim sentence/cell from the PDF
          "page": 0,                      // 1-based PDF page
          "process_id": "P1"              // route of the specimen; '' if not stated
        }
      ]
    }
  ]
}
```

`extraction.py` tolerates the **old** single-material shape
(`material_name` + flat `mechanical_properties`) for back-compat, and backfills
`value_num/min/max/qualifier` from `value_raw` whenever the model omits them.

### Sections (enum, Task 8)

`Mechanical, Thermal, Electrical, Physical, Optical, Rheological, Processing,
Descriptive, Composition/Reinforcement, Architecture/Structure` — aligned with
the app repo's `page6.py` `PROPERTY_CATEGORIES`. Free-text drift (e.g.
"Mechanical Properties", "Dielectric") is normalized to the enum on ingest by
`_norm_section`.

## Processing route per property (prompt 2.1)

A composite's properties depend on how the part was made, so every property
row carries the processing route of the specimen it was measured on.

- **Model side.** Routes are listed once per document under `processes` and
  referenced from each property by `process_id`, so the output grows by one
  short field per property. The same route at different settings (two cooling
  rates) is two routes. The prompt forbids guessing: no stated route (most
  vendor datasheets, as-received constituents, values quoted from other
  literature) means `process_id = ''`.
- **`process_type` enum** (`PROCESS_TYPE_ENUM`): Injection molding ·
  Compression molding / hot press · Autoclave · Out-of-autoclave (vacuum bag /
  oven) · Automated fiber placement / tape laying · Thermoforming / stamp
  forming · Filament winding · Pultrusion · Extrusion / compounding · Additive
  manufacturing · Liquid molding (RTM / infusion) · Welding / joining · Fiber
  spinning · Film / solution casting · Electrospinning · Heat treatment /
  annealing · Other. Drift is normalized by `_norm_process_type` (from the
  returned type, then from the printed name); the printed name is always kept
  in `process_name`.
- **Grounding** (`verify_processes`, run inside `verify_against_text`),
  deterministic like the value check:

  | `process_status` | Meaning |
  |---|---|
  | `grounded` | the quote naming the route is on the cited page and every number in `process_conditions` occurs in the PDF text (digit boundaries) |
  | `grounded_off_page` | same, but the quote is on another page |
  | `conditions_unverified` | quote found; a number in the conditions is not in the text |
  | `ungrounded` | the quote is not in the PDF text |
  | `unchecked` | no text layer to check against |
  | *(NULL)* | no route reported for this row |

  The route is context, not a value: its check never changes a row's `status`
  or `flag_reason`. An unverified route stays attached and marked, not dropped.
- **Not the same as** `test_condition` (the *test* condition, e.g. 23 °C, 50%
  RH) or the `Processing` section (process settings a document reports as
  values of their own); both are unchanged.
- **Rows:** `process_type, process_name, process_conditions, process_quote,
  process_page, process_status`. The dedup grain is unchanged, so re-ingesting
  an already-stored PDF does not fill its old rows.

## Unit normalization (Task 3)

`canonicalize()` maps each property to a **family** (by `property_name`
keyword), converts the value to a canonical unit with [pint], and stores:

- `unit_canonical` — human label for the family (e.g. `GPa`, `MPa`, `°C`,
  `g/cm³`, `ppm/°C`)
- `value_si` — the value in SI base units (Pa, K, kg/m³, …)

Plausibility is range-checked **after** conversion, so e.g. a modulus given as
`1200 MPa` (= 1.2 GPa) is no longer false-flagged against the GPa range. If the
unit can't be parsed or is dimensionally wrong for the family, the row gets
`status="unit_review"` instead of a guessed number.

Families with plausibility ranges (canonical units): tensile/flexural/shear/
storage modulus (GPa), tensile/flexural/compressive/shear strength (MPa), glass
transition / melting / crystallization / decomposition / HDT (°C), CTE
(ppm/°C), density (g/cm³), specific gravity (dimensionless), elongation (%).
Added 6 Oct 2026 for the most frequent unmatched names in the 15 Sep export
(plan 4.1/4.3): thermal conductivity (W/(m·K)), viscosity (Pa·s), fracture
energy G (J/m²; interlaminar mode I/II, GIc) and stress intensity K
(MPa·m^0.5; KIc) — a bare "fracture toughness" names neither and stays
unchecked —, fiber volume fraction and void content (volume %; `wt%` is
`unit_review`), crystallinity and water absorption (%), Poisson's ratio and
friction coefficient (dimensionless), use/processing temperatures (Vicat,
service, nozzle, mold … °C). With them the share of `ok` export rows that
get no unit or range check fell from 59.9 % to 41.9 %. Properties outside
the families are stored as-is with no range check.

Shield families (passthrough, checked first; validation fix B7) keep a
family keyword from catching another quantity: Weibull / specific / section
modulus; areal / linear / crosslink / energy / current … density; melting and
crystallization enthalpy, heat of fusion, crystallization kinetics, half-time
and rates; strength retention, specific strength; any "change",
"improvement factor" or "normalized" value; intrinsic / inherent / reduced
viscosity. A unit per linear density (`cN/dtex`, `g/den`, `gpd`) is a
specific quantity whatever the name says ("modulus of yarn").

Soft notes (status unchanged, in `flag_reason`): `note:bare_unit_guess:<family>:x<factor>`
when a unitless raw-family value was read by its magnitude (elongation 0.3 →
30 %, Vf 0.55 → 55 %; complaint A11), and `note:conflict_in_document:<n>_values`
on every row when one document gives different values for the same material,
property, test condition and processing route (compared in SI where the
family converts, so `100 MPa` and `14.5 ksi` agree; complaint C8).

Matching rules (2026-08 fixes):

- Short keywords (`tg`, `tm`, `hdt`, `cte`, `young`…) match on **token
  boundaries** — `tm` no longer hits "AS**TM**", `tg` no longer hits
  "ou**tg**assing".
- Dielectric / impact / tear / peel strength are **passthrough** families that
  shield the generic word "strength" from the MPa families (unit passed
  through, no SI conversion, no range check). Compression-after-impact (CAI)
  is caught *before* the impact shield; short-beam / bearing / open-hole /
  filled-hole and any other "…strength" fall to a generic MPa family at the
  **end** of the list.
- The raw families (CTE, elongation, specific gravity) honor the **printed
  unit** via an accepted-spelling map (dashes, `º`, and `X⁻¹` suffixes are
  folded): `2.3e-5 1/K` → 23 ppm/°C, `13 ppm/°F` → 23.4 ppm/°C, elongation
  `0.024 mm/mm` → 2.4 %. A value printed with **no unit** is decided by
  magnitude: elongation with `%` inside `value_raw` is percent; otherwise
  |v| < 0.5 is a strain fraction (×100), |v| ≥ 0.5 a percent; CTE |v| < 1e-3
  is 1/K (×10⁶), else ppm/°C. Anything else not in the map is
  `unit_review:unexpected_unit`, never a silent default factor.
- `_preprocess_unit` rewrites superscripts *before* NFKC (`10³ psi` → `10**3
  psi`, i.e. ksi; NFKC alone turned it into `103 psi`) and treats any
  letter+2/3 as a power except the `e` of scientific notation, so `N/mm2`,
  `kN/mm2`, `lb/in3`, `1e3 psi` all parse.
- Short keywords tolerate a trailing digit (`Tg2`, `CTE1`, `HDT1.8`) but not a
  trailing letter.

## Per-row status (Task 4 — nothing is dropped)

Every inserted row carries a `status` and (when not `ok`) a `flag_reason`.
Every check runs on every row and **every** reason is kept in `flag_reason`
(`; `-joined); the status is the first one raised in this precedence
(`extraction.STATUS_PRECEDENCE`, validation fixes of 6 Oct 2026):
`empty_value` → `value_mismatch` → `unverified` → `unchecked` → `quote_only`
→ `off_page` → `short_value` → `unit_review` → `out_of_range` → `ok`.

| status | meaning |
|--------|---------|
| `ok` | value grounded **on the cited page**, `value_num` agrees with `value_raw`, unit sane, value in range |
| `value_mismatch` | `value_num` / `value_min` / `value_max` are not the number printed in `value_raw` (a model that prints `2410` and returns 2140) |
| `unverified` | value (and `source_quote`) not locatable in the PDF text (Task 1) — **never** silently trusted |
| `unchecked` | no PDF text to check against (PyMuPDF missing, PDF would not open), or the cited page has almost no text while other pages are full (`text_poor_page`: a scanned page in a digital PDF) and the value is not on it — never `ok` without a check |
| `quote_only` | value not found as a number on any page; only a `source_quote` of ≥ 20 characters that holds the value starts on a page (`grounded_via_quote`) |
| `off_page` | value found, but not on the cited page — or the cited page does not exist or is missing (`grounded_off_page`) |
| `short_value` | value printed with fewer than 3 digits (`5`, `43`, `2.4`), on the cited page but with neither its unit nor a word of its property name inside the quote or within 60 characters (`short_value_without_context`): `2` next to "Table 2" is no evidence |
| `unit_review` | unit missing or dimensionally wrong for the property family (a bare temperature is assumed °C, converted, and still sent here as `missing_unit`) |
| `out_of_range` | value implausible **after** unit conversion |
| `empty_value` | value is blank / `n/a` / `-` / placeholder |
| `figure_estimate` | read off a plot / table image by `figures.py` (`origin='figure'`); unit sane, value in range, but an **estimate** — never `ok` unless a human promotes it (see FIGURES.md) |

Figure rows use the precedence `empty_value` → `unit_review` → `out_of_range`
→ `figure_estimate` (no grounding step: by definition the value is not in the
text) and carry `origin='figure'` + `figure_id`; text rows carry
`origin='text'`.

**Grounding matches numbers, not strings** (verifier 3, 6 Oct 2026). Every
page is tokenized once into numbers with their positions (`_PageIndex`);
every number printed in `value_raw` must occur on the page **as a number**:

- `1,200` = `1200` = `1 200`; `3.50` = `3.5`; `.5` = `0.5`; `0,496` (decimal
  comma) = `0.496`; `3.1e-8` = `3.1 × 10^-8` = `3.1 × 10⁻⁸`; `71. 7` (a text
  layer's stray space) = `71.7`; a model-flattened exponent `7.53 × 1013`
  matches the page's `7.53 × 10¹³`;
- digit boundaries hold: `200` ≠ `1,200`, `1.2` ≠ `11.25`, `2410` ≠ `12410`,
  `-18` ≠ `18`;
- a range end is a number of its own (`60` in `10-60`); `-` after a digit is a
  range dash, after a letter a hyphen (`Ti-6Al`), elsewhere a minus;
- `5.0 ± 0.2` grounds base and deviation separately (`5.0 (0.2)` and a
  deviation in its own column both count);
- a unit inside `value_raw` (`2410 MPa`) and unit powers (`kJ/m2`) are not
  part of the value.

Page text comes from PyMuPDF **spans** (`pdf_page_texts`): a raised, smaller
span is split off the number before it, so a footnote mark no longer glues
onto its value (`776` + raised `1` read as `7761` by `get_text()`) and an
exponent becomes `^-8`.

The **whole** `source_quote` is then looked up on the cited page, tolerant of
whitespace, line breaks and line-break hyphens (`compo- site`), with `...`
allowed to skip text. When the value lies inside the matched quote the row's
evidence is `cited_page_in_quote`; on the cited page but outside (or with a
quote that is not on the page — an invented one) it is `cited_page`. Both are
`ok`: on the 565 rows of the 15 Sep export whose PDFs are on disk
(verifier 6), 97.1 % of the rows the old rule accepted stay `ok`, but only
80.4 % reach `cited_page_in_quote` (plan threshold for making it the `ok`
rule: 90 %), so the strict level is reported through `evidence_level`, not
enforced. In the planted-error preview
(`paper/differentiation_20261006/planted_errors.py`) the live check now
catches a transposed digit 98 % (was 13 %), a decimal shift 97 % (23 %), a
last digit ±1 93 % (9 %) and the right value on a wrong page 100 % (0 %).
Readings that join digits across a space (`1 200`, `71. 7`) are taken within
one line only, so two table cells never merge into one number; a number
like `3.00` counts as short (trailing zeros match anything); a bare mantissa
(`7.53` of `7.53 × 10^13`) is not the number. Binding errors (another number from the same quote, the
neighbouring table cell, another property's row) and unit swaps are still
mostly missed: no string rule can see them (plan phase 8).

Until 6 Oct 2026 the two weak paths (`grounded_off_page`,
`grounded_via_quote`) left the row `ok` with a soft note; they are now the
review statuses `off_page` and `quote_only`. Values without a number
(`Excellent`, `V-0`) keep text grounding, with the same tolerant matching.

Every row also carries `evidence_level` — how its value grounded, strongest
first: `cited_page_in_quote`, `cited_page`, `off_page`, `quote_only`,
`unchecked`, `none` (figure rows: `figure`) — and `verifier_version`
(`extraction.VERIFIER_VERSION`, bumped on any rule change; NULL = checked
before versioning), so rows checked under an older rule can be found and
re-verified.

`review_queue.csv` is a `SELECT … WHERE status NOT IN ('ok', 'rejected')`
**view** over the DB, not a discard pile. It carries each row's `table_name`
+ `id`, `source_sha1`, `evidence_level`, `verifier_version` and three columns
for the reviewer: `review_action` (`promote` | `correct` | `reject`; blank =
promote, or correct when a corrected value is given), `value_corrected`,
`reviewed_by`. `python batch_ingest.py --promote review_queue.csv
[--reviewer NAME]` applies them per row:

- rows are found by `table_name` + `id` (a CSV without `id` falls back to the
  dedup grain, by `source_sha1` when present, `origin` included); only rows
  not already `ok`/`rejected` are touched, so a re-run is a no-op;
- `promote` → `status='ok'`; `reject` → `status='rejected'` (out of the queue);
- `correct` → `value_corrected` is stored and re-checked (unit + range; the
  PDF text is not at hand). Passing: `status='ok'`, `value` and the numeric
  columns take the corrected value, `value_raw` stays as printed. Failing:
  status unchanged, `review_action='correct_rejected'`,
  `correction_failed:<problem>` appended to `flag_reason`;
- the original `flag_reason` is kept (it used to be overwritten with
  `promoted`); `reviewed_by` (CSV cell, else `--reviewer`, else `$REVIEWER` /
  login name), `reviewed_at` and `review_action` record the decision.

Document-level outcomes that produce **no** rows: `scanned_no_text` (image-only
PDF, Task 10), `empty_extraction` (a reply came back without usable JSON or
materials), `truncated` (the reply was cut at the output limit,
`finishReason=MAX_TOKENS`), `request_failed` (no reply: retries exhausted or
the File API upload failed), `skipped_seen_sha1` (recorded in the run report
/ `sources` table).

`truncated` and `empty_extraction` are recorded per `pdf_sha1` in the
`extraction_failures` table (reason, attempts, finishReason, output tokens).
After `MAX_EXTRACTION_ATTEMPTS` (2) the PDF is skipped as
`skipped_failed:<reason>:<n>x` instead of being re-sent and paid for on every
run; `--retry-failed` re-sends it. A later success deletes the record.
`request_failed` is transient and not recorded.

## Classification (Task 5)

`classify_material()` uses the model's `material_class` enum as the primary
signal. A deterministic keyword fallback runs only when that field is
missing/invalid: a non-empty `fiber_volume_fraction` ⇒ Composite, else composite
keywords ⇒ Composite, else fiber keywords ⇒ Fiber, else Polymer. The old
haystack bug (repeating `material_name` N times, never reading `section`) is
gone — the fallback now reads name + matrix + fiber + sections + property names.

## Provenance & dedup (Task 6)

Every property row carries `source_pdf`, `source_sha1`, `page`, and
`source_quote`. Dedup grain:

```
(source_sha1, material_key, section, property_name, test_condition, value_raw)
```

`material_key` is the normalized lowercased `material_name` (fallback:
abbreviation) **plus the trade grade** when one is known — `peek|150g` vs
`peek|450g` — so two grades from one datasheet that share a value (density,
Tg…) are two rows, not one row and one silent "duplicate" (2026-08 fix).
`--migrate` / `pg_migrate.py --apply` re-key rows written before this rule
(`peek` + `trade_grade=150G` → `peek|150g`) so a re-ingest dedups against
them instead of doubling them. Re-ingesting the same PDF adds 0 rows; the
same property measured in a *different* PDF is kept as an independent repeat.

The `sources` logbook is keyed on `pdf_sha1` (content), not the basename — two
different PDFs called `datasheet.pdf` under different vendor folders are two
sources. `--migrate` rebuilds a legacy filename-keyed table in place.

`--promote` matches on the row `id` (see Per-row status), so blessing one
flagged row cannot touch a sibling, and a reviewer who edits `value_raw` in
the CSV still hits the row.

## New / changed DB columns

Added (additively) to `Polymers` / `Fibers` / `Composites_materials` by
`migrate.py` / `--migrate`. The legacy columns (`value`, `unit`, `english`,
`section`, …) stay populated so the CSV export and `page1.py` keep working;
`value` mirrors `value_raw`.

```
material_key, material_class, trade_grade, manufacturer, matrix, fiber,
fiber_volume_fraction, value_raw, value_num, value_min, value_max, qualifier,
unit_canonical, value_si, source_pdf, source_sha1, page, source_quote,
status, flag_reason, model, prompt_version, extracted_at,
origin ('text' | 'figure'), figure_id,
figure_ref, figure_link_score, figure_link_signals, image_url, image,
process_type, process_name, process_conditions, process_quote, process_page,
process_status,
verifier_version, evidence_level, reviewed_by, reviewed_at, review_action,
value_corrected
```

Plus the `extraction_failures` table (unusable replies per `pdf_sha1`). On the
shared Postgres all of these arrive through `python pg_migrate.py` (dry run)
then `--apply`; `batch_ingest --pg` refuses to run until then.

Plus the `figures` provenance table (figure-mining phase; see FIGURES.md).

`migrate.py` backs up the `.sqlite` to `<name>.sqlite.bak` first and is
idempotent (re-running adds nothing). A fresh DB created by `batch_ingest` gets
all columns up front.

## Large / scanned PDFs (Task 10)

- PDFs over ~15 MB or ~80 pages are uploaded via the **Gemini File API** and
  referenced by URI instead of base64-inlining (which would blow the request
  size limit).
- A PDF whose average extractable text/page is below `SCANNED_TEXT_PER_PAGE`
  (50 chars) is treated as scanned/image-only → `doc_status="scanned_no_text"`
  and skipped, so it can't produce confident-looking garbage. (OCR via
  `ocrmypdf`/`pytesseract` is a possible future route.)

## Reliability (Task 7)

`gemini_request()` retries 429/5xx and connection errors with bounded
exponential backoff, honoring `Retry-After` — mirrored from
`pdf_crawler.http_get()`. `temperature=0` throughout.

The API key travels in the `x-goog-api-key` header: `_request_with_retry`
takes any `key=` query parameter out of the URL before the request, so the URL
that `requests` writes into exception text (and from there into logs and the
`gemini_error:` run-report entry) never carries it; `redact_key()` masks one
anyway. Every reply's `finishReason` and token counts are read
(`reply_info`) and kept on the `Extraction`. The model stamped on rows is the
model in the request URL, read when the call is made (a runtime swap of
`extraction.GEMINI_MODEL` used to leave rows stamped with the import-time
model).

## Config / env

- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) read from the environment only — no
  hardcoded keys.
- Deps beyond the crawler: `pint` (unit normalization), `PyMuPDF`/`fitz` (text
  grounding + scanned detection). Optional: `ocrmypdf` for scanned PDFs.
