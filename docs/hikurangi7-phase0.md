# Hikurangi M5+ / 7-day feasibility and power gate (Phase 0)

Status: **research only — no predictor fitted, selected, deployed or scheduled**.
This is a target-feasibility audit, not a forecast and not a skill claim. It was
run before choosing a predictor, as instructed. No strategy sweep was performed.

- Audit version: `hikurangi7-phase0-v1`
- Protocol: `data/eval/research/hikurangi7_phase0/protocol.json`
  (hash `a5601586768b6e1fdb97833dca5404127e661ad5e8e3c9c644a390af7be6eae8`,
  declared before any score)
- Final run: `data/eval/research/hikurangi7_phase0/runs/20261202T215055Z-d200862/`
- Branch / HEAD at run: `laptop-backup-2026-10-27` / `d200862`
- Tests: `tests/test_hikurangi7_phase0.py`, 25 passed. Receipts:
  `data/eval/research/hikurangi7_phase0/tests_red.log` (module absent) and
  `tests_green.log`.

## Verdict (R7)

**NO-GO.** Two independent reasons:

1. **Power.** A plausible precursor effect — raising the 7-day M5+ probability
   by a factor of 2 on 10 % of weeks, mean-matched — reaches only **38 % power**
   at the full 37-year record. The blocked simulation does not reach 80 % power
   within **100 prospective years** (q = 0.10, RR = 2.0). The minimum detectable
   effect at the observed record is RR **2.81** on 10 % of weeks
   (ΔBrier 0.00175, BSS 2.68 %).
2. **Label certification.** The ComCat M5+ label is above its own maximum-curvature
   completeness (Mc = 4.5) but is **not homogeneous**: only 50–67 % of M5+ events
   carry a moment magnitude, and ComCat captures **73 %** of modern (2012+) GeoNet
   M5+ (37 % over 1990+). The label cannot be certified for a proper-score gate.

Either condition alone is sufficient. A target with ~3.85 independent M5+
mainshocks per year does not support a decade-scale proper-score validation of a
modest precursor.

## 1. What was audited

| item | value |
|---|---|
| region | Hikurangi bbox `174.6–179.9 E`, `42.4–37.0 S` (existing `REGIONS["hikurangi"]`) |
| magnitude floor | M5.0 |
| label | first/mainshock `LABEL_V2` (causal decluster, 200 km / 10 d, Uhrhammer scaling), 7-day horizon |
| issue clock | 00:00 UTC on each phase day; window is `[T, T+7 d)` |
| cadence | one issue per 7 days, non-overlapping within a phase |
| primary catalogue | USGS ComCat (the repo's canonical label catalogue) |
| comparison catalogue | GeoNet FDSN (local network; coverage cross-check only) |
| closure | `window_end + 24 h ≤ queried_through` (M5–6 reporting lag) |
| power design | blocked paired prospective simulation, 26-week blocks, 1,000 reps, one-sided α = 0.05, 80 % target |

All 7 deterministic stride phases (start offsets 0–6 days) were computed. They are
reported as **sensitivity to which weeks enter the sample**, never as 7 independent
datasets (Section 6).

## 2. Coverage certificate

The authoritative end of coverage is the ComCat query frontier, not the last event
in the file:

| field | value |
|---|---|
| `queried_through` | `2026-12-02T18:00:22.673759Z` |
| last observed event | `2026-12-02T16:51:04.571Z` (4,158 s before the frontier) |
| events in catalogue | 301,624 (1964-01-01 → 2026-12-02) |
| last 30 days, global | min 7 events/day, median 15/day, 0 zero-days, last full day 2026-12-01 |
| graded phase-0 windows | 1,926 |
| windows dropped as unknown (tail not closed) | 1 |

The last-event timestamp is explicitly **not** used as coverage: a quiet tail
would have no event and would still be fully queried. The audit uses the pull
state written by the ingestor and cross-checks that the global daily count does
not taper at the frontier. GeoNet has no separate query-state record; its
coverage is inferred from file mtime (`2026-12-02T18:09Z`) and its last event and
is marked uncertified. All labels use the ComCat frontier.

## 3. Magnitude completeness and label quality

Per-era, in-box. ComCat carries only M4.5+ globally, so its MAXC estimate is
floor-limited: `Mc = 4.5` says "M5 is 0.5 above the inclusion floor", not "the
catalogue is complete to 4.5". GeoNet carries M3+ and can estimate Mc below 4.5.

| era | catalogue | n | M5+ | Mc (MAXC) | b (MLE) | M5 usable | M5+ moment share |
|---|---|---:|---:|---:|---:|---|---:|
| 1990–1999 | ComCat | 190 | 57 | 4.5* | 1.06 | yes | 0.67 |
| 2000–2009 | ComCat | 276 | 49 | 4.5* | 1.74 | yes | 0.59 |
| 2010–2019 | ComCat | 362 | 82 | 4.5* | 1.45 | yes | 0.50 |
| 2020–2026 | ComCat | 187 | 53 | 4.5* | 1.32 | yes | 0.53 |
| 1990–1999 | GeoNet | 22,565 | 247 | 3.7 | 1.25 | yes | n/a (GNS) |
| 2000–2009 | GeoNet | 17,064 | 88 | 3.7 | 1.45 | yes | n/a |
| 2010–2019 | GeoNet | 8,515 | 69 | 3.5 | 1.18 | yes | n/a |
| 2020–2026 | GeoNet | 4,618 | 48 | 3.7 | 1.09 | yes | n/a |

`*` floor-limited. Consequences:

- **The M5 floor is above the ComCat inclusion floor in every era, so the floor
  itself is not truncated** — but there is no sub-4.5 ComCat data to estimate a
  true Mc. The b-value is unstable across eras (1.06 → 1.74 → 1.45 → 1.32),
  consistent with magnitude-type mixing and catalogue changes, not a stable GR
  population.
- **Magnitude basis is not homogeneous.** Half of 2010s M5+ and a third of 1990s
  M5+ are non-moment (`mb`, `ms`, `ml`). A 5.0 mb is not a 5.0 mww.
- **Cross-catalogue capture is partial and asymmetric.** Loose matching
  (200 km / 2 d, which tolerates epicentre disagreement) gives:

| era | ComCat M5+ | GeoNet M5+ | matched | ComCat captures | ComCat matched share |
|---|---:|---:|---:|---:|---:|
| 1990–1999 | 57 | 247 | 54 | 21.9 % | 94.7 % |
| 2000–2009 | 49 | 88 | 29 | 33.0 % | 59.2 % |
| 2010–2019 | 82 | 69 | 49 | 71.0 % | 59.8 % |
| 2020–2026 | 53 | 48 | 37 | 77.1 % | 69.8 % |

Neither catalogue is a superset. ComCat misses ~27 % of locally reported modern
M5+; GeoNet lacks ~30 % of ComCat's (mostly offshore) events. The 1990s capture
failure is a catalogue-scope boundary, not a rate change. **The label is not
certified** (`label_quality.certified = false`), and every rate below is a
ComCat-label rate, not an absolute Hikurangi M5+ rate.

## 4. Base rate, independent positives and uncertainty

Primary label (ComCat v2), phase 0, certified-closed windows only.

| era | windows | positives | rate | 95 % Wilson | positive episodes |
|---|---:|---:|---:|---|---:|
| 1990–1999 | 522 | 31 | 0.0594 | [0.0422, 0.0831] | 31 |
| 2000–2009 | 522 | 37 | 0.0709 | [0.0519, 0.0962] | 34 |
| 2010–2019 | 522 | 41 | 0.0785 | [0.0584, 0.1048] | 40 |
| 2020–2026 | 360 | 26 | 0.0722 | [0.0498, 0.1037] | 24 |
| **1990–2026** | **1,926** | **135** | **0.0701** | **[0.0595, 0.0824]** | **129** |

- Year-block bootstrap (37 calendar years): **[0.0587, 0.0830]**, design effect
  **1.17** (effective n ≈ 1,650). Clustering does not materially inflate the
  binomial interval.
- 142 v2-declustered M5+ mainshocks over 37 years = **3.85/yr**. Positive windows
  (135) are slightly fewer than events because two mainshocks occasionally share
  a week; positive *episodes* (129) are slightly fewer again because adjacent
  weeks can both be positive. There is no hidden reservoir of independent
  positives: ~4 per year is the information budget.
- v1 label for comparison: 154/1,926 = **8.00 %**. v2 removes the near-box
  aftershock-like events and lowers the rate by 1 point. The gate uses v2.
- GeoNet v2 label: 244/1,926 = **12.67 %**, block [10.53, 14.69], design effect
  1.97, 260 events (7.04/yr). This is the higher-rate alternative label, but it
  is the catalogue with the 2012 scope break (Section 3), so it cannot simply be
  substituted without a harmonised vintage.

## 5. Baselines and the proper score

Scored on the 882 phase-0 windows from 2010-01-01 onward, where every baseline is
causal and the Weibull parameters were fitted only on 1990–2009.

| baseline | Brier | n scored |
|---|---:|---:|
| constant (expanding mean) | 0.070306 | 882 |
| trailing 5-year climate | 0.070503 | 882 |
| Weibull renewal (time since last v2 mainshock, k = 0.96, scale = 95.0 d) | **0.070288** | 882 |
| ETAS reference (frozen Oct-2026 params; vintage-contaminated) | 0.078224 | 882 |

- The three clean baselines are within **0.000215 Brier** — a practical tie. The
  renewal shape is k = 0.96 (≈ exponential), so the catalogue has no extra
  7-day memory for fresh M5+ beyond a constant rate. The "strongest defensible
  catalog baseline" is therefore **≈ constant climatology**; selecting the
  Weibull by 0.000018 is noise, and the gate's conclusions do not depend on it.
- ETAS is *worse* here, not better. Its parameters were frozen in Oct 2026 after
  seeing the evaluation period, so it is an upper-ish reference, not a clean
  prospective baseline. It is excluded from R5 selection.
- Brier is the predeclared proper score. Log score was not used: with p ≈ 0.07
  and rare positives it is dominated by calibration tails and is less stable at
  this sample size. That is a limitation, not a claim that Brier is the only
  proper score.

## 6. The 7 stride phases are sensitivity, not replication

| phase | windows | positives | rate | episodes | ref power (q = 0.10, RR = 2) |
|---|---:|---:|---:|---:|---:|
| 0 | 1,926 | 135 | 0.0701 | 129 | 0.420 |
| 1 | 1,926 | 137 | 0.0711 | 129 | 0.446 |
| 2 | 1,925 | 137 | 0.0712 | 130 | 0.442 |
| 3 | 1,925 | 140 | 0.0727 | 128 | 0.408 |
| 4 | 1,925 | 138 | 0.0717 | 127 | 0.392 |
| 5 | 1,925 | 137 | 0.0712 | 128 | 0.414 |
| 6 | 1,925 | 136 | 0.0706 | 131 | 0.414 |

Spread 0.0026 (3.7 % relative); reference power 0.39–0.45. The phases are seven
alternative partitions of the *same* calendar; windows overlap across phases and
share the same earthquakes.

The pseudo-replication is measurable: the naive SD of the 7 phase rates divided
by √7 is **0.000312**, while the calendar-year block-bootstrap SE of the single
phase-0 rate is **0.006203** — a ratio of **0.050**. Treating the 7 phases as
independent would understate the standard error by about **20×**. They are
reported only to show that the base-rate estimate is not an artefact of choosing
Sunday vs Monday as the week start.

## 7. Power gate

### 7.1 Design

Blocked paired prospective simulation. An alternative is "the candidate is
calibrated and its true probability is `p_b × RR` on a fraction `q` of weeks,
with the remaining weeks rescaled so the total expected count is unchanged"
(mean-matched). Outcomes are drawn from the candidate; the statistic is a
one-sided paired test on Brier differences aggregated into 26-week blocks;
power is the fraction of 1,000 simulated prospective runs with t > 1.645. The
alarm mask is drawn independently of `p_b`, so the alternative is not handed the
baseline's own ranking.

**Placebo / no-skill check:** with a permuted alarm mask and outcomes drawn from
the baseline, P(ΔBrier > 0) = **0.000** and P(candidate worse) = **0.604**. The
paired Brier test is directional: it does not manufacture skill from nothing.
The real risk is selection among many candidates and label variants, which is why
the protocol predeclares one target and forbids a sweep.

### 7.2 Minimum detectable effect at the observed record (N = 1,926)

| alarm fraction q | MDE risk ratio | MDE ΔBrier | MDE BSS | mean shift on alarm weeks |
|---|---:|---:|---:|---:|
| 0.02 | 6.62 | 0.003171 | 4.86 % | +0.392 |
| 0.05 | 3.85 | 0.002069 | 3.17 % | +0.198 |
| 0.10 | 2.81 | 0.001749 | 2.68 % | +0.125 |
| 0.20 | 2.13 | 0.001550 | 2.38 % | +0.079 |
| 0.30 | 1.72 | 0.001077 | 1.65 % | +0.050 |

The analytic paired-sample check is internally consistent: the required N at
the MDE is ~1,900–2,265 windows against 1,926 observed.

### 7.3 Power at plausible example alternatives (observed record)

| q | RR | ΔBrier | power |
|---|---:|---:|---:|
| 0.10 | 1.25 | 0.000034 | 0.089 |
| 0.10 | 1.50 | 0.000134 | 0.179 |
| 0.10 | 2.00 | 0.000537 | 0.381 |
| 0.10 | 3.00 | 0.002150 | 0.797 |
| 0.20 | 2.00 | 0.001213 | 0.765 |
| 0.30 | 2.00 | 0.002078 | 0.965 |

### 7.4 Required prospective duration for 80 % power

| q | RR | years |
|---|---:|---:|
| 0.02 | any tested RR (≤3) | > 100 |
| 0.05 | 3.0 | 75 |
| 0.10 | 2.0 (predeclared plausible) | **> 100** |
| 0.10 | 3.0 | 50 |
| 0.20 | 2.0 | 50 |
| 0.20 | 3.0 | 15 |
| 0.30 | 2.0 | 30 |
| 0.30 | 3.0 | **7.5** |

The only route to a decade-scale answer is an effect that is both large
(RR ≥ 3) and broad (≥ 30 % of weeks). A 7.5-year run at q = 0.30, RR = 3 is the
most optimistic *realistic* cell in the grid; a precursor affecting a tenth of
weeks at RR 2 is not measurable in a career.

### 7.5 Equal alarm budget

Power rises steeply with the number of alarms because information is proportional
to `q × N` (roughly, the number of alarm-weeks), not to `N` alone:

- q = 0.02 (~1 alarm per year): MDE RR 6.6 — effectively no test.
- q = 0.05 (~1 per 5 months): MDE RR 3.85.
- q = 0.10 (~1 per 10 weeks): MDE RR 2.81.
- q = 0.20 (~1 per 5 weeks): MDE RR 2.13.
- q = 0.30 (~1 per 3 weeks): MDE RR 1.72, but this is no longer a selective alarm.

Any operational claim must fix the budget *before* scoring: a system that alarms
on 30 % of weeks and a system that alarms on 2 % cannot be compared on hit rate.

## 8. Horizon / cadence sensitivity

`stride = horizon` so each row is internally non-overlapping.

| horizon | stride | windows | positives | rate | ΔBrier (q = 0.10, RR = 2) | power |
|---|---:|---:|---:|---:|---:|---:|
| 7 d | 7 d | 1,926 | 135 | 0.0701 | 0.000557 | **0.402** |
| 14 d | 14 d | 963 | 65 | 0.0675 | 0.000578 | 0.246 |
| 30 d | 30 d | 449 | 35 | 0.0780 | 0.000631 | 0.110 |

At a fixed **risk ratio** and alarm fraction, lengthening the horizon does *not*
buy power: the number of independent windows falls roughly in proportion to the
horizon, and the positive rate barely rises. The 7-day target is the best of
these three for this effect family. (A fixed *absolute* probability gain would
behave differently; that is a different alternative and was not the predeclared
one.)

## 9. Hashes and provenance

Inputs (SHA-256, bytes):

| input | bytes | sha256 |
|---|---:|---|
| `data/raw/usgs.comcat/20261202T180020Z-c1eb0029.parquet` | 16,297,724 | `dcb8c380…38cd1a9e` |
| `data/raw/geonet.fdsn/20261202T180901Z-e4dfa060.parquet` | 5,211,794 | `f0151459…951278` |
| `data/raw/usgs.comcat.versions/20261202T180022Z-3c533c6a.parquet` | 1,442,542 | `67167d1f…0e8090` |
| `data/raw/usgs.comcat/pull_state.json` | 103 | `6e789c8c…2ab18e` |
| `src/eqpred/regions.py` | 4,253 | `3e3c7582…8fa73f` |
| `src/eqpred/catalog.py` | 11,437 | `713b319d…c59439` |
| `src/eqpred/eval/decluster.py` | 8,182 | `9e46cd6f…82ffcb` |
| `scripts/research/hikurangi7_phase0.py` | 61,066 | `48d37398…bf5605` |
| `tests/test_hikurangi7_phase0.py` | 10,784 | `62394178…5c7c` |

Full hashes are in the run's `manifest.json`; every output file is hashed in
`checksums.json` (`summary.json`, `summary.md`, `manifest.json`,
`execution.log`). Runs are append-only under `runs/<UTC>-<git sha>/`, indexed in
`index.jsonl`; the run directory refuses to overwrite an existing one.

## 10. Limitations (read before quoting any number)

- **No true point-in-time catalogue.** `available_at` is modelled (origin +
  magnitude-dependent delay, or first ComCat version where trusted). The audit
  gates outcomes by `available_at`, but it is not an archived as-of snapshot.
- **Labelled shadow, not truth.** The ComCat label captures 73 % of modern
  GeoNet M5+ and uses mixed magnitude types. The GeoNet label has a 2012 scope
  break. The true Hikurangi M5+ rate is bracketed by 7.0 % (ComCat) and 12.7 %
  (GeoNet) weekly positives; neither is certified.
- **Eras are explored, not pristine.** 1990–2026 has been used repeatedly in this
  repository. This audit does not treat it as a holdout.
- **MAXC is a crude Mc estimator**, floor-limited for ComCat and biased at small
  n (49–82 M5+ per era). The b-values are descriptive, not a completeness proof.
- **Cross-matching is positional** (200 km / 2 d). It tolerates epicentre
  disagreement but can still misassign events in sequences; magnitude scales are
  not harmonised (GeoNet is uniformly `GNS`).
- **Power model is an oracle.** The candidate is calibrated and its alarm mask is
  independent of the baseline. A real predictor has estimation noise and its
  alarms will correlate with the baseline, so its power is **lower** than these
  numbers. The MDE is therefore a best case.
- **Monte Carlo error.** 1,000 reps for headline cells, 500 for duration curves;
  MDE RR is ±~0.05. Random alarm masks are redrawn per q, so MDE cells are not
  paired.
- **Brier only.** Log score and region/shape diagnostics were not scored.
- **Data latency shortens the usable lead.** The concurrent intake audit
  (`docs/hikurangi7-intake-v1.md`) measured GeoNet archive answers at ≥2.0 days
  old. A predictor built on that archive can only use features through `T−2 d`
  for a call issued at `T`, so the *effective* pre-event lead is ~5 days even
  though the label horizon is 7. This audit scores the label, not feature
  availability; any candidate must carry its own `available_at` gate.
- **No multiple-comparison correction is needed here because no candidate was
  tested**; conversely, any future candidate compared across several labels,
  regions or phases must predeclare and adjust. Do not choose the best of the
  7 phases and call it significant.
- **No edits to existing artifacts.** This work created only new files. The
  `scripts/research/README.md` index line was deliberately not added because the
  task forbids editing existing artifacts; add it in a later consolidation pass.

## 11. Reproduce

```
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_phase0.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_phase0.py --emit-protocol
.venv/Scripts/python.exe scripts/research/hikurangi7_phase0.py --run
```

`--emit-protocol` refuses to overwrite a different declaration; `--run` refuses
a missing or mutated protocol and writes a new run directory. `--quick` is not
provided: the expensive part is the label build, and a partial run would be a
different audit.

## 12. Files

- `scripts/research/hikurangi7_phase0.py` — the audit (pure functions + `--run`)
- `tests/test_hikurangi7_phase0.py` — 25 tests, hermetic
- `data/eval/research/hikurangi7_phase0/protocol.json` — pre-registration
- `.../tests_red.log`, `.../tests_green.log`
- `.../index.jsonl` — append-only run index
- `.../runs/20261202T215055Z-d200862/summary.json` — every table and verdict
- `.../runs/20261202T215055Z-d200862/summary.md` — compact human summary
- `.../runs/20261202T215055Z-d200862/manifest.json` — inputs, policy files, git, python
- `.../runs/20261202T215055Z-d200862/checksums.json` — output hashes
- `.../runs/20261202T215055Z-d200862/execution.log` — executed log
- `.../runs/20261202T214846Z-d200862/` — preceding run of the same computation
  before a summary-formatting-only edit; numbers are identical and it is kept
  rather than deleted (append-only history).
