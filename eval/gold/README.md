# Gold set for the extraction eval harness

Each gold case is a pair:

- `<name>.pdf` — the source PDF (a real datasheet/paper)
- `<name>.json` — the hand-labeled expected extraction

> **The PDFs are not in this branch.** They are published papers and vendor
> datasheets that we hold for internal evaluation but cannot redistribute.
> The `.json` labels are ours and are included, so the harness runs as soon as
> you drop the matching PDFs into this folder. Filenames are listed in each
> `.json` under `source_pdf`. Ask Mathias for the internal copy of the set.

Run the harness from the project root:

```bash
export GEMINI_API_KEY=...
python -m eval                      # score every gold case against live extraction
python -m eval --baseline prev.json # print the aggregate delta vs a prior report
python -m eval --selfcheck          # offline check of the scoring logic (no API)
```

`python -m eval` runs `extraction.extract_from_pdf` + `verify_against_text` on
each PDF and scores:

- **material presence** — precision/recall of expected materials found
- **(material, property) presence** — precision/recall of expected properties
- **value-within-tolerance** — fraction of matched properties whose value is
  within `tolerance_pct` of gold, **compared in SI** so a ksi/MPa or GPa/MPa
  unit difference is not counted as a miss

## Gold JSON schema

```jsonc
{
  "pdf": "<file>.pdf",
  "notes": "where the values came from / what this case tests",
  "materials": [
    {
      "material_name": "string",
      "aliases": ["substrings that should match the predicted name"],
      "material_class": "Polymer | Fiber | Composite",
      "properties": [
        {
          "property_name": "string",
          "aliases": ["substrings that should match the predicted property_name"],
          "value_num": 0.0,        // single value (omit for a range)
          "value_min": 0.0,        // range low (optional)
          "value_max": 0.0,        // range high (optional)
          "unit": "MPa",           // unit of value_* as written here
          "tolerance_pct": 5,      // allowed deviation when value-matching
          "figure_ref": "Fig. 6"   // linkage label (optional): the figure the paper's
                                   // TEXT cites for this value; "" = the text states it
                                   // without citing any figure; omit = unlabeled
                                   // (scored by `python -m eval --link-check`)
        }
      ]
    }
  ]
}
```

## Current cases

| case | what it exercises |
|------|-------------------|
| `tc920_pc_abs` | **3 materials in one datasheet** (fiberglass UD tape, carbon UD tape, neat resin) — multi-material separation + no cross-contamination; ksi/Msi vs MPa/GPa; Tg range 70–75 °C |
| `tc910_pa6` | single composite (carbon/PA6); ksi/Msi → MPa/GPa normalization |
| `tc1200_peek` | carbon 5HS woven / PEEK laminate; 0° RTD values; ISO/AITM methods |
| `tc1100_pps` | carbon 5HS woven / PPS laminate; EN 2597 method (different matrix/standard) |
| `pekk_pps_thermoforming_fig6` | **`"kind": "figure"`** — a journal paper's Figure 6 stress–strain plot (PPS vs PEKK): peak stress + strain at break read off the curves, **±15 %**; scores only `origin='figure'` rows, reported under `figure_aggregate` |

Figure cases add `"kind": "figure"`, `"figure_page"` and
`"figure_caption_prefix"` at the top level; the harness runs the text pass
(for material context) + `figures.run_figure_stage` and scores the mined rows
with the same scorer. Keep their `tolerance_pct` wide (10–15) — reading a
plot is approximate and the eval must not pretend otherwise.

**Linkage labels** (`figure_ref` per property) feed the offline
`python -m eval --link-check`: it locates each labeled value's sentence in
the PDF text, harvests the PDF's figures locally (no API), runs
`figure_links` on stub rows, and reports linkage recall (over labeled-cited
values) and false links (over labeled-uncited values) — once with the
citation tiers only and once with the `--figure-link-fallback` ablation.
Label only what the paper actually does: a datasheet table value that cites
nothing is `""`, and a value whose citing sentence precedes the quote is
still labeled with its figure — measured recall is supposed to expose what
the linker cannot reach. Citation-rich journal papers are the cases that
grow this metric's denominator (see FOLLOWUPS A1 on growing gold).

## Adding a case

1. Drop the PDF in this folder.
2. Open it, read the values, and write `<name>.json` (label only values you can
   see verbatim — the harness rewards grounded, correct values, not volume).
3. Run `python -m eval --gold-check` (offline, no key): proves every material
   alias, property alias and number in your JSON actually occurs in the PDF
   text, so a typo or a value read from the wrong table is caught before it
   silently drags the live score down.
4. Re-run `python -m eval`. Aim for 8–10 cases (RUNBOOK P2.12) spanning polymer
   / fiber / composite and at least one multi-material and one range-valued
   sheet.

## Diagnosing a surprising score

A live run keeps its evidence: `eval/last_run/<case>.extraction.json` holds the
full model output per case (gitignored), and each `per_pdf` entry in the report
carries a `pred_summary` (predicted material names + property names). If a
case passes `--gold-check` but scores 0.0 live, the problem is on the
extraction side — open the dump and look at what came back.
