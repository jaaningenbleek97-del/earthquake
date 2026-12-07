# Carbon High scoring/provenance audit — v1

Independent reproduction of the scoring and provenance leads in
`docs/carbon-high-followup.md`. The Carbon High review is treated as a set of
claims to test, not as findings to transcribe: each one is exercised here against
the current worktree, and a claim that does not reproduce is reported as refuted
with the guard that already exists.

**Status: read-only.** Nothing in this audit writes a ledger, prediction batch,
model, recipe, schedule or frozen research output. Every write probe ran in a
`tempfile.mkdtemp()` directory; artefacts under `data/` were opened read-only.
No commit was made and no service was deployed.

- Runner: `scripts/research/carbon_high_audit_v1.py`
- Tests: `tests/test_carbon_high_audit_v1.py` (hermetic; synthetic fixtures only)
- Results: `data/eval/research/carbon_high_audit_v1/matrix.json`,
  `v2_compare.json` (the read-only v1/v2 grading comparison), `execution.log`,
  `tests_red.log`, `tests_green.log`
- Branch/HEAD at run time: `laptop-backup-2026-10-27`, recorded in `matrix.json`.

## Summary

| # | Claim | Verdict | Severity |
|---|-------|---------|----------|
| 1 | Region aliases (`alpine_fault` ↔ `alpine`) break joins | **reproduced** | high |
| 2 | Grading unifies on `LABEL_V2` across `score`/`saved_calls`/`csep`/`battery` | **reproduced** (not unified) | high |
| 3 | `week_mask` silently falls back to overlapping days | **reproduced** (hunt confirm stage: 1068 overlapping vs 36 strided days) | high |
| 4 | Batch pruning rewrites unchanged files; new batches are not atomic | **reproduced** (every daily run rewrites all 35 files) | high |
| 5 | `insar_verify.py` tolerates mid-file JSONL corruption | **reproduced** (interior bad line vanishes silently) | high |
| 6 | Davidson battery omits `train_end` and the +40 d publication shift | **reproduced** (9.51 % vs 0.78 % alarm width) | high |
| 7 | Catalog-card date-line grid cells collide (`kermadec_e00`/`w00`) | **reproduced** (8 cells, 4 unique names) | medium |
| 8 | Catalog-card b-value fitted at the wrong magnitude floor | **reproduced** (global b = 0.60 vs 1.02) | medium |
| 9 | Catalog-card mutates its input frame | **refuted** (copy guard present and effective) | — |
| 10 | SPF feature is not prefix-invariant | **partially reproduced** (causal truncation clean; the leak is the threshold vintage in `battery.py`) | high |
| 11 | Frozen prospective calls graded under v1 | **partially reproduced** (rule exists; 0 of 344 closed calls flip) | medium |
| 12 | `score.py` and `saved_calls_score` use different graders | **reproduced** (6.2 % of 11 390 cards disagree v1↔v2) | medium |

## 1. Region alias split — reproduced, high

`src/eqpred/regions.py:18-26` stores the Alpine box as key `alpine` with
`"name": "alpine_fault"`. Cards and `ledger.parquet` carry the display name;
`REGIONS` is keyed by the id.

Live artefacts (`region_strings_in_artifacts`):

| source | `alpine_fault` | `alpine` |
|---|---|---|
| `data/predictions/ledger.parquet` (11 506 rows) | 2 857 | 0 |
| card JSON (`batch-*.json`) | 2 857 | 0 |
| `data/eval/frozen/ledger.json` (628 entries) | 0 | 157 |

`alpine_fault` is not a `REGIONS` key (`alias_join_probe` → `unresolved_in_regions:
["alpine_fault"]`). The consequence is not a miss, it is silence:
`vote_freeze.saved_call_rows` (`vote_freeze.py:697-701`) sets `closed_hit = None`
when `region not in REGIONS`, which renders as `waiting` forever. A synthetic
pair of otherwise identical calls confirms it (`alias_grading_probe`):

```
{"alpine": "hit", "alpine_fault": "waiting"}
```

**Repair.** One join key only. Add `REGION_BY_NAME = {spec["name"]: key for key,
spec in REGIONS.items()}` and resolve display names at the boundary; raise on an
unknown region instead of treating it as an open window. Persist the key (not the
label) on new ledger rows; keep the old column untouched for frozen history.

## 2. Answer-key selection — reproduced, high

Three different rules are live:

- `decluster.current_label_version()` defaults to **1**; no caller wraps grading in
  `use_label_version(...)`.
- `vote_freeze.saved_call_rows:693` chooses the key from the model-id string:
  `lv = 2 if model_id.startswith("v2.") else 1`. `working.30d`, `card.7d`,
  `open.3d`, the empty id and `None` therefore grade v1; only `v2.*` grades v2.
- `csep.py:288` calls `fresh_hits(...)` with **no** `label_version`, so it takes
  the v1 default. That happens to match the head it scores
  (`mainshock.FRESH_MODEL_ID = "fresh.mainshock.v1"`), but the key is implicit:
  repointing csep at a v2 head would keep grading v1 with no error, and no row
  records which key produced its hit.
- `battery.py` never calls `fresh_hits`; its Davidson path has a separate defect
  (finding 6).

The rule is not academic. Two ledger entries with the same region, date and
magnitude but ids `plain.30d` and `v2.30d` receive opposite verdicts:
`{"plain.30d": "hit", "v2.30d": "miss"}` (v1 sees a fresh M7; v2's Uhrhammer
window from an earlier M8 200 km away covers it).

**Repair.** Make the key explicit at every call site (`label_version=LABEL_V2`
where the v2 answer key is intended), store `label_version` on each graded row,
and derive a track's key from its declared metadata rather than its name. Emit a
parallel v2 view; do not rewrite v1 columns. For csep, the explicit key must
match the head being scored (`v1` today) — the defect is the silence, not the
current value.

## 3. Silent overlap fallback — reproduced, high

`honest.week_mask` returns the original daily mask whenever the strided sample is
below `MIN_WEEKLY = 80` (`honest.py:49-69`). Only `fallback=False` prevents it.
`hunt.py:631-633` takes the default for all three stages.

Real counts from `hunt_stage_counts` (feature calendar 1964-01-01…2026-12-02,
catalogue end 2026-12-01):

| stage | candidate days | default kept | `fallback=False` kept | overlap factor |
|---|---|---|---|---|
| discover | 18 963 | 633 | 633 | 1.0 |
| **confirm** | **1 068** | **1 068** | **36** | **29.7** |
| replay | 2 863 | 96 | 96 | 1.0 |

The confirm era is 2016-01-01…2018-12-31; a 30-day stride leaves 36 mornings,
below the 80 floor, so every confirm-day test runs on daily, heavily overlapping
labels. `confirm_mask` feeds the confirm-stage Spearman, Brier and block
bootstrap (`hunt.py:378, 424-431`), so the effective sample size is inflated and
the labels are serially dependent. Discover and replay are not affected today.

Default-taking call sites also remain in `scripts/research/alignment_conjunction.py`,
`alignment_delay.py`, `bz_south_storm_sweep.py`, `bz_south_sweep.py` and
`src/eqpred/eval/{aftershock,earth_state,foreshock}.py` (full list in the matrix).

**Repair.** Pass `fallback=False` everywhere and set `min_keep` from the horizon
(≈25 for a 30-day stride), so confirm keeps its 36 strided mornings and the thin
sample is stated as a power limit rather than silently replaced by 1 068
overlapping days. Do not raise the count by relaxing the stride.

## 4. Prune rewrites unchanged files; new batches not atomic — reproduced, high

`predict.replace_window_batches` (`predict.py:164-181`) walks **every**
`batch-*.json`, rebuilds `kept`, and then:

```python
if kept:
    path.write_text(json.dumps(kept, indent=2), encoding="utf-8")   # always
else:
    path.unlink()                                                    # deletes history
```

`begin_issue` calls it unconditionally on every run that has a fresh morning
(`predict.py:210`). Probe on temp files with `issue_days = {2030-01-01}`:

```
removed = 0; files_rewritten = [batch-20200101…, batch-20200102…]; bytes_unchanged = true
```

So each daily run re-serialises the whole card history even when nothing changes,
and a crash inside `write_text` can leave a truncated JSON batch — the same
mid-file corruption class as finding 5. The `unlink()` branch removes a file
entirely when all its cards fall in the issue window, which conflicts with the
"issued cards are frozen" rule. New batches are written with `out.write_text`
(`predict.py:348`), not `safe_io.write_json`.

**Repair.** Skip a file when its local `removed == 0`; write through
`safe_io.write_json` (temp file + `os.replace`) under `file_lock`; replace
`unlink()` with an atomic write of `[]` (or move to `data/predictions/archive/`)
so no issued card file disappears. Tests pin both the current and repaired
behaviour.

## 5. `insar_verify.py` mid-file corruption — reproduced, high

The uncommitted worktree change replaces a strict list comprehension with a
loop that `continue`s on **any** `json.JSONDecodeError` (`insar_verify.py:30-42`).
The comment says "in-flight partial line", but there is no check that the bad
line is last.

Probe against the real parser (heavy sibling modules stubbed; only `_recs` runs):
3 records, interior line corrupted → 2 parsed, 1 dropped, no error; trailing
partial line → 3 parsed, 1 dropped (legitimate). `check_integrity` then prints
`manifest lines: len(recs)`, so the loss is invisible.

The live manifest is currently clean — `data/eval/research/insar_raw/_manifest.jsonl`,
3 402 lines, 0 unparsable — so this is latent, not an active data loss.

**Repair.** Fail on any interior parse error with the line number; tolerate only
the final line when it fails to parse *and* the file does not end with a newline
(an append in flight). Report `raw_lines` and `parsed` separately. Leave the
existing shadow-protocol edit and `docs/gravity-shadow-v1.md` untouched (owner
decision, not this audit's).

## 6. Davidson lag/cutoff — reproduced, high

`battery.davidson_test` (`battery.py:40`) calls
`significant_windows(spf, quakes, version=version)` — no `train_end`. The
function then computes its p95 and per-series peak quantile over the **whole**
record (`davidson.py:150-186`), including the 2019+ holdout it is about to score.

`build_features` does the opposite (`build.py:94-102`): `train_end="2018-12-31"`,
then the SPF series is shifted **+40 days** because "Polar.html posts ~40 days
late — do not alarm on a peak we have not seen" (`build.py:96-98`), then the 20 %
train budget is applied. The battery applies neither the shift nor the budget.

Holdout measurement (2019-01-01…2026-01-09, 5 M8s):

| variant | time in alarm | M8 in window |
|---|---|---|
| battery (no `train_end`) | **9.51 %** | 0/5 |
| locked `train_end` | 9.28 % | 0/5 |
| locked + 20 % budget | 0.78 % | 0/5 |
| issued recipe (+40 d shift, then budget) | 0.77 % | 0/5 |

The battery's alarm is ~12× wider than the alarm the project actually issues.
That does not change the M8 verdict here (0/5 in all variants), but it means the
battery is not testing the issued product. The threshold-vintage effect is small
in the holdout: 6 of 2 566 days (0.23 %) differ between `train_end=None` and the
locked vintage — real but secondary to the width and shift mismatch.

**Repair.** `significant_windows(..., train_end="2018-12-31")`, then the same
+40 d shift and `apply_train_budget` as `build.py`; label the output as the
issued-alarm test. Write it as a new `battery_v2.json` — `data/eval/battery.json`
is a historical research output and must not be overwritten.

## 7. Catalog-card grid IDs — reproduced, medium

`grid_cells` builds the suffix from the loop indices only
(`catalog_card.py:296-318`):
`name = f"{region['name']}_{i}{j}"`. Kermadec crosses the date line, so
`lon_spans` returns two spans and the 2×2 loop runs twice:

```
kermadec: 8 cells, 4 unique names — kermadec_00/01/10/11 each appear twice
```

Hikurangi and Alpine are unique. Any per-cell keying (saved forecasts, joins,
diagnostics) silently merges the east and west halves.

**Repair.** Include the span ordinal: `kermadec_e00` / `kermadec_w00`, and assert
name uniqueness per region in the test suite.

## 8. Catalog-card b-value floor — reproduced, medium

`score_region` filters the local catalogue to `magnitude >= source_floor`
(`catalog_card.py:228-229`) and then fits b at `M0 = 4.5`
(`catalog_card.py:244`):

```python
b = fit_b_value(mag[day_index < cut], M0)
```

When `source_floor > 4.5` (global M7 targets, floor 5.0), the sample contains no
event below 5.0 but the MLE assumes a 4.5 cutoff, so b is biased low and clipped
at 0.6. `fresh_daily_rate(..., m0=source_floor)` then uses that b to attenuate
the rate behind a covering quake.

| region | target | floor | current b | b at floor |
|---|---|---|---|---|
| global | 7.0 | 5.0 | **0.600** (clipped) | 1.021 |
| kermadec | 6.0 | 4.5 | 0.796 | 0.981 |
| hikurangi | 5.0 | 4.5 | 0.975 | 1.088 |
| alpine | 5.0 | 4.5 | 0.917 | 1.070 |

Synthetic GR (b = 1.0, Mc = 5.0, n = 4 000): fit at 4.5 → 0.60; fit at 5.0 → 0.90.
Effect on the covered-day rate for global M7 behind an M8: gap 3.1 mag,
`10^-0.6·3.1` vs `10^-1.021·3.1` = 20.2× overestimate; behind an M8.2 (gap 3.3)
24.5×. Kermadec is ~3.9×.

**Repair.** Fit on the same sample and floor that the rate uses:
`fit_b_value(mag, source_floor)`. Guard with a test that recovers b ≈ 1 on a
synthetic truncated GR sample.

## 9. Catalog-card input mutation — refuted

`_as_reported` copies before touching columns (`catalog_card.py:58-64`) and
`_in_region` copies when it has to add `lat`/`lon`. The probe calls both on a
frame with no `lat`/`lon` and confirms the caller's frame is unchanged
(columns and values). The claimed mutation is not present in this worktree; the
copy guard is the thing a future edit would have to remove. A regression test
now pins it.

## 10. Prefix invariance — partially reproduced, high

`significant_windows` is a causal local filter: truncating the raw records at
2022-01-01 **and** setting `train_end` to 2021-12-31 leaves every earlier flag
unchanged (16 607 days before the 45-day margin, 0 differences). Truncating at
2022 with a fixed 2018 vintage is also clean, because the threshold sample is
unchanged.

The defect is the vintage itself. With `train_end=None` (the battery path) the
p95 and peak quantiles are recomputed from the full record, so the holdout sets
its own thresholds: 6 of 2 566 holdout days (0.23 %) flip versus the locked
vintage. The mechanism matters more than the count: the code path is
non-causal even where the numeric effect is small, and it is the same path that
produces the 12× alarm-width mismatch in finding 6.

**Not yet covered:** an end-to-end `build_features(raw[:T])[:] ==
build_features(raw)[T]` test. One `build_features` pass exceeded 6 minutes and
had to be killed for this audit (≈3 300 columns, as-of joins over five raw
sources); a prefix test needs two passes per cut. This is recorded as a blocker,
not a pass.

**Repair.** Require `train_end` on every historical scoring path; add the
truncation test for `significant_windows` now and extend it to any builder that
normalises on its own series once the runtime problem is solved (subset columns
or cache a partial build).

## 11. Frozen ledger v1/v2 grading — partially reproduced, medium

628 entries, 344 closed. Re-grading on a copy of the catalogue:

```
v1 hits 46 / 344 · v2 hits 46 / 344 · flips 0 · v1_only 0 · v2_only 0
model ids graded v1 by prefix: "", "None", "card.7d", "open.3d", "working.30d"
```

The name-based rule is real (finding 2), but on the current prospective sample it
changes no outcome. Reporting it as a scoring error today would overstate the
evidence; it is a latent rule defect with a demonstrated synthetic flip and no
observed live flip yet.

## 12. Score-semantics parity — reproduced, medium

`score.py` grades cards with `nearmiss.grade_card` (tolerance box: 0.1 mag,
time grace, km grace). `saved_calls_score` grades the frozen ledger with
`fresh_hits` (causal first-shock declustering). They are different questions
answered by different code, and both are presented as "hit".

11 390 closed cards from `batch-*.json`:

| comparison | disagreements | hit rate |
|---|---|---|
| `grade_card` vs fresh v1 | 27 (0.24 %) | 34.73 % vs 34.50 % |
| `grade_card` vs fresh v2 | 734 (6.44 %) | 34.73 % vs 28.29 % |
| fresh v1 vs fresh v2 | 707 (6.21 %) | 34.50 % vs 28.29 % |

So the answer key alone moves 6.2 % of historical verdicts and 6.2 percentage
points of hit rate. `grade_card` is close to v1, not to v2.

**Repair.** Name the two semantics explicitly (tolerance hit vs first-shock hit),
keep both columns, and never present one as the other. Any v2 headline must be
emitted as a separate versioned view; the v1 ledger stays byte-identical.

## Proposed repairs — order and blockers

1. **Non-controversial, no historical output touched:** alias resolution (1),
   explicit `label_version` (2), `fallback=False` + `min_keep` (3), prune skip +
   atomic writes + no unlink (4), insar interior-line failure (5), grid suffixes
   (7), b-value floor (8). Each has a failing test in
   `tests/test_carbon_high_audit_v1.py` marked `xfail(strict=True)`, so a repair
   turns the suite red until the marker is removed.
2. **Needs a new versioned output, not an edit:** battery correction (6, 10) →
   `battery_v2.json`; v2 ledger view (11, 12) → new research artifact with its
   own attempt id.
3. **Product decision, not mechanical:** which grader is the official "hit"
   (12). Both can coexist, but the UI/report wording must say which one is shown.

Blockers recorded in `matrix.json`:

- `data/eval/battery.json`, `data/predictions/ledger.parquet`, the recipes and
  the frozen ledger are historical outputs; every repair above must write beside
  them, never over them.
- The `insar_verify.py` change is uncommitted work by another agent; the proposed
  fix supersedes it and needs an owner decision. It was left untouched here.
- Full-table prefix invariance is blocked by `build_features` runtime (>6 min per
  pass, killed).
- `hunt` confirm would have 36 non-overlapping mornings; any confirm-stage claim
  after the repair must state that power limit.

## Reproduce

```
.venv/Scripts/python.exe scripts/research/carbon_high_audit_v1.py
.venv/Scripts/python.exe -m pytest tests/test_carbon_high_audit_v1.py -q
.venv/Scripts/python.exe -m pytest tests/test_carbon_high_audit_v1.py -q --runxfail   # red log
```

`--quick` skips the catalogue-heavy probes (hunt counts, Davidson, b-value,
prefix, v1/v2 comparison) and is only a smoke test.
