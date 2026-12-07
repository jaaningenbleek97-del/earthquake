# Carbon integrity + catalog scoring repairs — v2 (research only)

Repairs for Carbon High findings **4**, **5**, **7** and **8**, built as isolated
research tools. Nothing here is deployed: `src/` is untouched, no card, batch,
ledger, recipe, model or schedule was written, and `insar_verify.py` (a
separately owned, dirty file) was neither imported nor edited.

- Manifest verifier / publication: `scripts/research/carbon_integrity_v2.py`
- Tests: `tests/test_carbon_integrity_v2.py` (22 passing)
- Catalog comparator: `scripts/research/carbon_catalog_v2.py`
- Tests: `tests/test_carbon_catalog_v2.py` (13 passing)
- Results: `data/eval/research/carbon_integrity_v2/` and
  `data/eval/research/carbon_catalog_v2/run2/`
- Branch at run time: `laptop-backup-2026-10-27` (recorded in each `summary.json`).

**Scope statement.** This document distinguishes three things that are easy to
conflate: primitives that were actually exercised on real data + synthetic
fixtures (validated), proposed repairs that are not wired into the production
path (not deployed), and descriptive score deltas from a reused historical
period (not a prospective skill claim).

## 1. Finding 5 — corrected manifest verifier

### Rule

`scan_jsonl` classifies every physical line independently:

| state | verdict |
|---|---|
| malformed line before the end | hard error, exact line number |
| malformed **last** line that ends with `\n` | hard error (`malformed_terminated_last`) |
| malformed last line with **no** trailing newline | skipped as `trailing_incomplete` (in-flight append), warning only |
| valid last line with no trailing newline | parsed, warning only |
| blank interior line | warning (strict mode turns it into an error) |
| parsed object missing a required manifest field | schema error |

`physical_lines`, `terminated_lines`, `n_records`, `n_blank` and the parser
counts are reported separately, so a dropped record cannot hide behind a
"line count" on the summary line. CRLF, LF, BOM and mixed line endings are
recognised.

### Real read-only result

`data/eval/research/insar_raw/_manifest.jsonl`:

```
physical_lines = 3402
terminated_lines = 3402
records = 3401
blank = 1 (line 1201)
errors = 0
trailing_incomplete = none
sha256 = c21f55de…1999f4
```

- 3401 records, 0 unparsable. The 3402-vs-3401 gap is a genuine blank line at
  line 1201, not a lost record. The file mixes CRLF records with a bare-LF
  blank line, which is why `newline_style` is `mixed`.
- File verification: 3401/3401 exist with the recorded size; 0 missing,
  0 size mismatch. A deterministic 25-file sha256 spot check also matched.
- **Not done:** a full sha256 pass. The manifest records **110.85 GB** across
  3401 files; hashing it all would be a multi-hour job and was deliberately not
  claimed. `--hash` supports it; `--hash-sample N` is the honest spot check used
  here. This is byte-level evidence for 25 files, not all 3401.

The existing `insar_verify.py` still silently skips any unparsable line. That
file is out of scope by ownership; the corrected tool is standalone.

## 2. Finding 4 — atomic append-only publication

`publish_batch(directory, payload, stem=..., key_fields=(...))`:

1. Serialises deterministically, writes to a unique `.<name>.<pid>.<uuid>.tmp`
   in the same directory, `flush` + `os.fsync`.
2. Publishes with `os.link(tmp, target)` — atomic and **fails on an existing
   name**, so no clobber and no window where a reader sees a partial file.
3. On a name collision: identical content returns `identical_existing` (mtime
   and bytes untouched); different content gets `-2`, `-3`, ….
4. Optional duplication filter reads existing batch files **read-only**,
   drops records whose key already appeared (including duplicates inside the
   new payload), and returns `n_duplicates` / `duplicate_keys`. It makes no
   assertion or requirement that old batches changed; the probe verifies their
   bytes and mtimes independently.
5. There is no prune/delete code path. The only file ever unlinked is this
   call's own temp file.

Synthetic isolated probe (executed by the real script in a deleted temp dir),
all ten checks true:

```
dedupe_kept_only_new, dedupe_count,
old_bytes_unchanged, old_mtime_unchanged,
identical_content_not_rewritten, identical_path_same,
collision_gets_new_name, both_batches_exist,
old_still_unchanged_after_collision, no_temp_files_left
```

A unit test additionally monkeypatches `os.link` to fail and asserts that the
target never exists and no `.tmp` is left behind.

### Limitations

- Dedupe auto-discovers JSON-list files in the publication directory; use an
  explicit `existing_paths` for a mixed directory.
- `os.link` requires the temp file and target on the same volume (they are, by
  construction). Real concurrent-process contention was not stress-tested;
  only a simulated link failure and sequential collisions were.
- Directory-entry fsync is not performed on Windows.

## 3. Finding 7 — split-span grid IDs

`legacy_grid_cells` reproduces production naming. `grid_cells_v2` adds the
span ordinal for a date-line box: `kermadec_e00` / `kermadec_w00`. Single-span
regions keep their existing names, so no unrelated join keys change.

| region | cells | unique legacy names | unique fixed names | same boxes | collision |
|---|---|---|---|---|---|
| hikurangi | 4 | 4 | 4 | yes | no |
| alpine | 4 | 4 | 4 | yes | no |
| kermadec | 8 | **4** | **8** | yes | **yes** |

The eight kermadec cells were actually scored (M4.5, 30 d, production
`score_region`, b floor equal). Legacy-key merging is not cosmetic — the two
halves have different frequencies:

| legacy key | fixed cells | `said` (east, west) | `happened` (east, west) | max \|Δ information gain\| |
|---|---|---|---|---|
| `kermadec_00` | `_e00`, `_w00` | 0.136, 0.622 | 0.206, 0.885 | 0.456 |
| `kermadec_01` | `_e01`, `_w01` | 0.333, 0.075 | 0.518, 0.096 | 0.266 |
| `kermadec_10` | `_e10`, `_w10` | 0.073, 0.526 | 0.106, 0.739 | 0.311 |
| `kermadec_11` | `_e11`, `_w11` | 0.196, 0.383 | 0.262, 0.743 | 0.741 |

Per-cell scores are descriptive diagnostics, not a skill claim; most cells are
negative and the highest (`kermadec_w01`, +0.0009) is indistinguishable from
zero.

## 4. Finding 8 — b-value floor, and the audit's equal-floor assumption

The scorer filters the local catalogue at `source_floor = max(4.5, target-2)`
and then fits b at `M0=4.5` on the **train-cut** sample. For global M7 the
floor is 5.0, so the sample contains no event below 5.0 while the MLE assumes
a 4.5 cutoff: b is biased low and clipped at 0.6.

The comparator ran the production `score_region` twice with only the fit floor
changed (same sample, cut, clock, ETAS rate, `available_at` handling and level
match; the module symbol is patched and restored). Real catalogue: 301 624
rows, 22 983 days, cut after 2008-12-31 (index 16 436).

The `clock: "observed_at"` field in `b_floor_comparator.json` names the frame's
post-`_as_reported` column. `_as_reported` substitutes `available_at` when that
column exists, so the fit uses the same reporting clock as the scorer; it is
not an unaware-observation clock.

| region | target | source floor | b current (train, fit 4.5) | b at floor (train) | b at floor (all history) | audit's "b at floor" | audit number reproduces? |
|---|---|---|---|---|---|---|---|
| global | 7.0 | 5.0 | 0.600 | **0.966** | 1.021 | 1.021 | all-history only |
| hikurangi | 5.0 | 4.5 | 0.975 | 0.975 | 1.088 | 1.088 | all-history only |
| alpine | 5.0 | 4.5 | 0.917 | 0.917 | 1.070 | 1.070 | all-history only |
| kermadec | 6.0 | 4.5 | 0.796 | 0.796 | 0.981 | 0.981 | all-history only |

**The audit's regional rows are a sample/clock artifact, not a floor effect.**
When `source_floor == M0 == 4.5`, `fit_b_value(mag, M0)` and
`fit_b_value(mag, 4.5)` are the same call on the same sample; b cannot change.
All three regional "b at floor" values reproduce only when the fit uses the
whole history instead of the train cut — the same mistake the audit attributed
to the code. Therefore:

- Do **not** quote 1.088 / 1.070 / 0.981 as corrected regional b. The current
  0.975 / 0.917 / 0.796 are unchanged and correct for the current clock.
- The genuine correction is global only, and the matching-clock value is
  **0.966**, not the audit's all-history 1.021. Using 1.021 here would leak the
  holdout into the fitted b.
- The repair primitive is `fit_b_value(mag[day_index < cut], source_floor)`.

### Score effect

| region / horizon | information gain before | after | mean said before → after | happened |
|---|---|---|---|---|
| global M7 30 d | −0.1016 | **−0.2756** | 0.4330 → 0.3417 | 0.6147 |
| global M7 7 d | −0.0369 | **−0.1306** | 0.1121 → 0.0737 | 0.2021 |
| hikurangi M5 30 d | −0.2284 | −0.2284 | unchanged | 0.2936 |
| alpine M5 30 d | −0.1126 | −0.1126 | unchanged | 0.1055 |
| kermadec M6 30 d | −0.1356 | −0.1356 | unchanged | 0.2202 |
| regional 7 d rows | unchanged | unchanged | unchanged | — |

Fixing the bias makes the global catalog card **worse**, not better: the
corrected b shrinks the rate more behind a covering shock, lowering `said`
while the outcome frequency is unchanged. This is a useful negative result:
removing a coding bias does not create forecast skill, and this is not evidence
for or against the live cards. All numbers are in-sample descriptive scores on
a reused 2009+ period, not a prospective ledger score.

## 5. What is validated, what is not deployed, what the scores mean

**Validated primitives (tests + real execution):**
- strict JSONL classification (interior error vs terminated-last error vs
  unterminated tail) and line accounting;
- existence/size verification of all 3401 manifest entries; 25-file sha256
  spot check;
- atomic no-clobber publication, collision suffixing, identical-content
  idempotency, read-only dedupe, no-delete behaviour;
- split-span cell naming and uniqueness, with the same boxes as production;
- b-floor arithmetic on the scorer's own sample/clock;
- comparator isolation (production catalogue frame hash unchanged before/after,
  protected files unchanged).

**Not deployed:**
- `src/eqpred/eval/catalog_card.py` still uses `fit_b_value(..., M0)` and still
  emits duplicate kermadec cell IDs. `data/eval/catalog_card.json` is unchanged
  (sha256 `53193ab1…35dc`).
- No change to `predict.py`, `insar_verify.py`, cards, batches, ledger,
  schedules or `docs/research.md`.

**Not claimed:**
- No calibrated probability, no new forecast skill, no replacement for the
  live cards. The global score got worse under the correction; the regional
  scores were byte-identical because their floors already matched.
- No full-manifest sha256 verification (110.85 GB).
- No concurrent-writer stress test of the publication path.

## 6. Reproduce

```bash
.venv/Scripts/python.exe -m pytest tests/test_carbon_integrity_v2.py tests/test_carbon_catalog_v2.py -q
.venv/Scripts/python.exe scripts/research/carbon_integrity_v2.py --out data/eval/research/carbon_integrity_v2/hash_sample --hash-sample 25
.venv/Scripts/python.exe scripts/research/carbon_catalog_v2.py --out data/eval/research/carbon_catalog_v2/run2
```

Both CLIs refuse to overwrite an existing result set in the chosen `--out`
directory (exit 3), so a rerun must use a new directory.

### Artifact hashes (final runs)

| artifact | sha256 |
|---|---|
| `carbon_integrity_v2.py` (hash-sample run) | `70a9a608…25bca` |
| `test_carbon_integrity_v2.py` | `a9f77dec…f26640` |
| `carbon_catalog_v2.py` | `c8e73dc6…ee23aa` |
| `test_carbon_catalog_v2.py` | `cc0a4dc9…a4a1b6` |
| manifest | `c21f55de…1999f4` |
| `carbon_catalog_v2/run2/summary.json` | `44e57686…8cfeeee` |

Full hashes are in each directory's `hashes.json`. The first catalog run
(`carbon_catalog_v2/` without `run2`) is retained; its only defect was a
reporting boolean (`fixed_names_unique`) that was computed from the legacy
collision flag. `run2` is the authoritative full run. The first integrity run
(`carbon_integrity_v2/`, no hash sample) is also retained; `hash_sample/` is the
authoritative final-version run because the CLI gained `--hash-sample`
afterwards.

### Logs

- `data/eval/research/carbon_integrity_v2/tests_red.log` — initial collection
  failure (both modules absent), then green in `tests_green.log` (22 passed).
- `data/eval/research/carbon_catalog_v2/run2/tests_red.log` (same RED evidence)
  and `tests_green.log` (13 passed).
- `execution.log` in each result directory records the real run, counts,
  runtimes and exit status.
