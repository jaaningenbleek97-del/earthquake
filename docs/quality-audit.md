# Quality check — 19 November 2026 (New Zealand)

## Scope

Checked the local checkout on `laptop-backup-2026-10-27`: automated tests, Python compilation, JavaScript syntax, read-only API responses, browser tab navigation and public-facing wording. No training, pipeline rebuild, schedule changes, forecast edits, model edits, commits or pushes were requested or performed. Existing untracked alignment scripts were left intact.

This is a bounded engineering and wording audit, not proof that every scientific method or every possible application path is correct.

## Verified

- Full automated suite: **516 passed** (final run, 89.22 seconds).
- `node --check src/eqpred/ui/static/app.js`: passed.
- Python compilation of `src` and research scripts: passed.
- `git diff --check`: no whitespace errors; Git reports LF/CRLF conversion advice for app.js.
- Live local HTTP checks: ping, snapshot, globe, ledger, day view, series, quakes, tapes, idea bench and catalog benchmark returned HTTP 200 and parseable JSON.
- Snapshot, globe, ledger and series responses also passed strict JSON validation (no NaN/Infinity constants).
- Browser: all ten tab buttons select their intended panel. Updated How it works page displays. Main card explanation matches its displayed estimate and usual-rate comparison. Technical model labels are behind an expandable section, not presented as measured causes. No horizontal overflow in the tested desktop viewport. Final browser console: zero errors and warnings.
- Checked rendering only: did not press research-training, save-card or delete-card controls.

## Fixed

- Working-card text could say a model stayed at the usual rate even when its displayed estimate differed. Both the joined-card and latest-live-row display paths now use a clear, display-only explanation. Numeric fields and stored rationales remain unchanged.
- Raw model labels were shown as “Uses …”, implying they explained the individual forecast. They are now labelled technical diagnostics, with a statement that they are not measured causes or per-card contributions.
- “Typical year” labels were misleading for 3-, 7- and 30-day windows; replaced with “Usual rate”.
- Removed stale September/October exam dates and claims that repeatedly explored later years are an untouched exam from the How it works page.
- Reworded probability explanations as experimental model estimates, not established frequencies.
- Added an inline favicon to remove the browser's missing-icon error. Updated the script URL version so returning browsers load the corrected JavaScript.
- Invalid JSON/UTF-8 save requests now return a plain, consistent error message instead of a technical decoder message.
- README now describes the actual globe/dashboard, explains its local-only nature and links to How it works.
- Added regression tests for these corrections, observing failures before the corresponding fixes.

## Outstanding: research validity

Earlier Bz/alignment conversation summaries were too strong. `docs/research.md` now carries a prominent correction; original reports are preserved.

- All four research scripts use the shared **30-day** horizon. Five days of driver delay is not a five-day outcome test.
- Missing inputs become false/off flags in several research rules.
- Those scripts use the default first aftershock-filter version, not the stricter second version.
- The strict all-four alignment had no discovery-sample firing rows, so it cannot support a claim of no effect.
- Correlation gates are not forecast calibration tests or demonstrations of improvement against the usual-rate baseline.
- Storm diagnostic future shifts wrap the final rows incorrectly; the negative Dst-step label also incorrectly calls storm intensification a sudden commencement.
- The earlier “1 day in 2,867 (0.14%)” statement is inconsistent and must not be reused.
- The two added Bz names are listed in the runnable idea registry but have no `_signals_for` implementation. They document standalone attempts, not working idea-bench builders; do not treat a silent empty scan as another negative result.
- Lunar “declination” is an orbital-latitude proxy and `tidal_strain` is an approximate global index, not measured fault stress. Eclipse flags are not validated eclipse predictions.

These require a separate versioned research-correction pass, tests on timing/missingness and appropriate reruns. They were not silently repaired by rewriting old results. A failed significance gate means insufficient evidence under that test, not proof that a physical effect is impossible.

## Outstanding: environment

The project interpreter's `pip check` reports two dependency conflicts:

- browser-harness 0.1.13 requires pillow 12.3.0; installed pillow is 13.0.0.
- globus-cli 3.43.0 requires click >=8.4,<8.5; installed click is 8.5.0.

Neither caused a failure in this test run. They were not automatically downgraded, because these tools may share dependencies with other uses. Ruff is not installed in this virtual environment, so no Ruff lint pass is claimed.

## Preserved

Frozen models, recipes, issued cards and prospective ledgers were not edited. Daily-card routines were not disabled or duplicated. Changes remain local and uncommitted; nothing from this audit has been published to GitHub.
