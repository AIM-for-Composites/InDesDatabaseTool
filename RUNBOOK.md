# Immediate-action runbook

Prioritized, do-it-now plan distilled from a full code review + a multi-lens
decision evaluation of the proposed fully-autonomous crawler. Companion to
[`FOLLOWUPS.md`](FOLLOWUPS.md) (which has the detailed findings). Most items are
in the **InDeS** repo (`AIM-for-Composites/InDesDatabaseTool`, branch
`agentic_code`) or its provider consoles; a few are local AIM fixes.

## Decision verdict (do this read first)

**Do not build the full open-web autonomous loop yet. Phase it.** The feature
that makes the database trustworthy — dual-LLM consensus — is dead code (Gemini
silently disabled), and extraction accuracy has never been measured. Automating
breadth on top of an unmeasured, single-LLM extractor multiplies an unknown
error rate by 365×/year. The crawl layer (AIM `pdf_crawler.py`) is the strong
part; the blockers are all in the InDeS code the merge would pull in. Source
supply is already adequate (41 validated PDFs from clean API lanes). **Earn
automation by proving accuracy on the clean core first.**

Two verified corrections to earlier assumptions:
- AIM `pdf_crawler.py:539` **already** validates the `%PDF` magic byte (now
  hardened — see item L1). The magic-byte gap is only in the InDeS
  `Downloader.py`.
- `Scheduler.py:25–31` is mislabeled "daily 02:00 UTC" but actually uses
  `trigger="interval", minutes=1` — it fires the **whole crawler every 60
  seconds**. Trust the code, not the comment (item P1.6).

---

## P0 — right now (the credential bleed)

Both repos are PUBLIC; assume the keys are already scraped.

- **P0.1 Revoke + rotate both leaked keys.** Gemini hardcoded at
  `page_files/categorized/Backend/Pdf_DataExtraction.py:138`; Gemini + OpenAI in
  the committed `langchain-env/Lib/.env`. Revoke in Google AI Studio / Cloud
  console + OpenAI dashboard, re-mint, set **hard budget caps + alerts**, scan
  usage logs for abuse in the exposure window.
- **P0.2 Move the key out of the URL.** `DocToDB_eval_v2.py:~114, ~1106` pass
  the Gemini key as a `?key=` query param (leaks into logs) → use the
  `x-goog-api-key` header.
- **P0.3 Freeze automation.** Don't run `Scheduler.py` or import the unsafe
  modules until P1/P2. Disable any existing scheduled task.

## P1 — within 24 hours

- **P1.4 Purge secrets from git history.** `git filter-repo`/BFG on a fresh
  `--mirror` clone (back it up first), force-push, make the repo private during
  the rewrite, enable GitHub Push Protection + secret scanning. Rotation (P0.1)
  is still mandatory — history purge alone doesn't un-leak.
- **P1.5 Stop committing the venv/DB/caches.** `.gitignore` + `git rm -r
  --cached langchain-env/ materials.db pdf_extraction_cache.json chroma_store/
  downloads/ .env` (~52k files); add a pinned `requirements.txt`.
- **P1.6 Fix `Scheduler.py`** → `CronTrigger(hour=2, minute=0)` for the daily
  job (the every-60-seconds bug).
- **P1.7 Fix the cache data-loss.** `DocToDB_eval_v2.py` schema key
  `mechanical_properties` (:358) vs `properties` everywhere else; cache
  write-back (:1733) drops all properties on cached re-runs. Standardize on
  `properties`, add a `PROMPT_VERSION` cache key, delete the poisoned
  `pdf_extraction_cache.json`.
- **P1.8 Magic-byte guard in InDeS `Downloader.download_pdf`** (it has none) —
  require `b"%PDF-"` + a PyMuPDF open before saving. (Port from AIM, item L1.)

## P2 — this week

- **P2.9 Re-enable Gemini.** `max_output_tokens` missing from `_GEMINI_DEFAULTS`
  (~257) → swallowed `KeyError` (~1098/1140) → `df_gemini` always empty → the
  "dual-LLM" is GPT-only. Add the key (or `.get(default)`), stop swallowing the
  error — **or honestly relabel output as single-model.**
- **P2.10 Make modules import-safe.** Move `DocToDB_eval_v2` import-time network
  call/threads (:146, :682) and the entire at-import Excel pipeline in
  `Backend/Pdf_DataExtraction.py` (:214–295) behind functions / `__main__`.
- **P2.11 Consolidate the 4–5 drifted prompt/schema copies** into one source of
  truth (mirror AIM `extraction.py`, `PROMPT_VERSION`-stamped). `page1.py`'s
  exact-match `section` filter must stay aligned with the section enum.
- **P2.12 Measure accuracy.** Grow the gold set (now 4 cases) toward 8–10 and
  run `python -m eval` — the precision/recall baseline that has never been run.
  Wire it as a regression gate.

## ⛔ Hold until all gates are green

- No daily scheduler (weekly/manual captures ~all the value at a fraction of the
  cost/risk; composites data moves monthly-to-yearly).
- No self-expanding DuckDuckGo discovery in an unattended loop — it's the one
  path (critical) to bulk-downloading paywalled/pirated full text under your
  name. Keep discovery a human-approved allowlist.
- No open-web journal scraping — stay on OpenAlex/arXiv/Unpaywall/S2 + a curated
  ~10-URL vendor-datasheet seed list. Store extracted facts + provenance, never
  journal PDF bytes.
- Go/no-go gate before any scheduled run: keys rotated + history purged + caps ·
  Gemini fixed or honestly relabeled · imports safe · magic-byte in · kill
  switch + per-run budget cap + daily summary alert · idempotent dedup proven ·
  3 supervised dry-runs.

---

## Local AIM fixes already applied (this repo)

- **L1 — Hardened the magic-byte check** in `pdf_crawler.py:539`: now requires
  `b"%PDF-"` in the first bytes **and** (when PyMuPDF is available) that the
  bytes open as a non-encrypted, ≥1-page document — rejecting paywall/login HTML
  mis-served as `application/pdf`. Verified against real-PDF / paywall-HTML /
  truncated / empty inputs.
- **L2 — Expanded the eval gold set** to 4 cases (`tc920_pc_abs` 3 materials,
  `tc910_pa6`, `tc1200_peek`, `tc1100_pps`) toward the 8–10 target for a
  meaningful precision/recall baseline.
- **L3 — 2026-08-15 bugfix batch** (commits `4e9a4cf..401783f`, see
  `FOLLOWUPS.md` A3 for the human steps it triggers): value parser (U+2212
  minus flipped signs; `±` mangled `1,200 ± 100`), unit families (`tm` matched
  "AS**TM**"; bare `strength` swallowed dielectric/impact strength; CTE and
  elongation ignored the printed unit; `N/mm2` unparseable; specific gravity
  false-flagged), grounding (short numbers verified against `ISO 527-3`),
  identity (`material_key` ignored `trade_grade` → multi-grade rows silently
  dropped), `sources` keyed on basename (same-name PDFs re-extracted forever),
  `--promote` over-matching, File-API path without retry + a 4xx retried 3×,
  crawler blacklisting transient failures, `generate_queries.py` ImportError,
  and the Space `data_loader` publish gate. 176 regression tests in `tests/`.

## Validation fix plan of 6 Oct 2026 (`docs/fix_plan_20261006.md`)

Phases 1–4 are on branch `validation-fixes-20261006` (pipeline); phases 5–6 are Space update "i"
(`hf_agent_deploy/space_update_20261006_i/`, built on the unpushed "h" and pushed together with it).
Details: `EXTRACTION.md` (statuses, evidence levels, review trail) and, in the Space, `OPERATIONS.md`.

Pipeline side (in this order, before `batch_ingest.py --pg` will write again):

1. `python pg_migrate.py` (dry run), read the listed changes, then `python pg_migrate.py --apply`. It adds
   `verifier_version`, `evidence_level`, `reviewed_by`, `reviewed_at`, `review_action`, `value_corrected` and
   the `extraction_failures` table; `batch_ingest.py --pg` refuses to ingest until it has run (additive,
   idempotent, like the earlier migrations).
2. Review: `python batch_ingest.py --promote review.csv [--reviewer NAME]` applies the CSV per row, matched
   by `table_name` + `id`; `review_action` is `promote` | `correct` (with `value_corrected`, re-checked) |
   `reject` (status `rejected`, out of the queue). The original `flag_reason` is kept.
3. `python batch_ingest.py --retry-failed` re-sends PDFs skipped after two unusable Gemini replies
   (truncated / empty), recorded in `extraction_failures`.
4. Canary (6.5): once, on this branch with the validation fixes (verifier version 6 or later),
   `python -m eval --canary-record` and commit `eval/canary_expected.json`. Not on the older code: verifiers
   1–6 deliberately move the `ok` share (stricter `value_mismatch`, new families and shields, short-value
   and decimal-comma rules), so an expectation recorded before them fails for intended changes. From then on `python -m eval --canary` before every deploy and every model or
   prompt change; it fails when mean recall or value accuracy drops more than 0.05, the `ok` share moves more
   than 0.10 either way, or one document loses more than 0.10 recall. Needs the key.

Space side (update "i"):

5. Push `hf_agent_deploy/space_update_20261006_i/push_space_update.ps1` ("h" + "i", tagged
   `deploy-20261005-kg2` → `deploy-20261006-i`). The Space's vendored `extraction.py`, `batch_ingest.py`
   and `pg_mirror.py` do not contain phases 1–4 yet; syncing them is a separate step after the migration.
6. Health page after the rebuild; `python staging_cycle.py --max-pdfs 5` (in the Space checkout, against
   the shared database) before autonomy goes back on.
7. Secrets: `AGENT_ALERT_WEBHOOK_URL`; `AGENT_BACKUP_REPO` (private dataset) + `HF_TOKEN`. After the first
   nightly backup, one restore check — `python -m agent.backup restore --from hf:<stamp>` — written into the
   table in the Space's `OPERATIONS.md`.
8. Rollback of a Space deploy (code only; the schema changes are additive):
   `git clone <space> rb && cd rb`, `git read-tree -u --reset <previous tag>`,
   `git commit -m "Roll back to <tag>" && git push origin HEAD:main`.

Phase 7 (after the deploy; all against the shared database, DATABASE_URL / DB_*):

9. `python reverify.py --count` (7.1: documents by where their page text comes from), then
   `python reverify.py --report reverify_out` (7.2: old -> new status, nothing written; the plan expects 6-7 % of
   `ok` rows to leave `ok`). Read `reverify_out/summary.json` and `changed_rows.csv`, then
   `python reverify.py --apply --report reverify_out`. No Gemini call. Rows a person decided, figure rows and
   rejected rows are never touched; documents without page text keep their old verdict (empty verifier_version).
10. Undo any batch of changes: `python undo_changes.py list --kind "reverify v6"` and
    `python undo_changes.py undo --kind "reverify v6" --apply` (also `--since/--until/--by`; review decisions and
    second readings are recorded the same way, in `row_history`).
11. Audit (7.3 / 7.7): `python audit.py sample --out audit_<date>` writes `reviewer_A.csv` / `reviewer_B.csv`
    (about 300 rows each, 50 shared); both reviewers fill in `verdict`; then `python audit.py score audit_<date>`
    for the precision of `ok` rows with its interval, the binding share of the errors and kappa.
12. Gold with page and quote (7.4): `python -m eval.gt_convert` (already run: `eval/gold_gt/`, 463 of 672 values
    located; the 120 ambiguous ones list candidate pages in their JSON for a person to settle).
    `python -m eval --gold-dir eval/gold_gt --gold-check` checks them.
13. With the key: `python -m eval --ablation` (7.5, checks on vs off; `--cached` re-runs offline later),
    `python -m eval --repeat 2` (7.6, rows that change between two reads).
14. Second reading (6.12) — measure before switching it on:
    `python -m eval --second-reading --model <stable second model>`; if 'agree' is right often enough to be
    worth its tokens, set the Space variables `AGENT_GEMINI_FALLBACK_MODEL` and `AGENT_SECOND_READING_PER_DAY`
    (or run `python second_reading.py --model <m> --limit 50 [--apply]` by hand).

## What only you can do (needs consoles / the InDeS repo)

P0.1–P0.2, P1.4–P1.8, P2.9–P2.11 are in the InDeS repo or provider consoles and
can't be done from here. The full per-item detail (exact commands, verification,
rollback, pitfalls) was produced by the runbook review — ask to expand any item.
