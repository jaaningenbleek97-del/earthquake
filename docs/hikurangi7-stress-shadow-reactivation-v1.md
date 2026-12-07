# Hikurangi-7 stress-shadow reactivation feasibility (v1)

**Status: research only. NO-GO at the predeclared feasibility gate; the locked
forecast diagnostic was not run.** Nothing here is a forecast, a precursor claim,
or a scientific null. No card, recipe, model, issued ledger or schedule was
touched; nothing was committed or pushed; no branch was switched; `src/` was not
modified; zero bytes were downloaded.

- Audit version: `hikurangi7-stress-shadow-reactivation-v1`
- Protocol: `data/eval/research/hikurangi7_stress_shadow_reactivation_v1/protocol.json`
  (declaration SHA-256 `198529789cf36858b4f7e220f7aa6bbfd5ee1dcc39df635554be4df4933e9e13`;
  file-byte SHA-256 `677dde015dac0bb106c81258b51c1b7476ecf37599f79f73c709ee3e5eb66e2f`,
  recorded in `protocol.sha256`. The declaration hash is over the sorted declaration
  body; the file hash is over the serialized file. Both are stated so they are not
  confused.)
- Headline run: `data/eval/research/hikurangi7_stress_shadow_reactivation_v1/runs/20261203T111322Z-3377053/`
- Earlier runs kept append-only: `…/runs/20261203T110611Z-3377053/`,
  `…/runs/20261203T110823Z-3377053/`, `…/runs/20261203T111016Z-3377053/`
- Tests: `tests/test_hikurangi7_stress_shadow_reactivation_v1.py`, **27 passed**
  (`…/logs/tests_red.log`: module absent, 17 errors on the first vertical slice;
  `…/logs/tests_green.log`). The other 10 are later gate/protocol regression tests
  added after the core was green; they are not claimed to have failed first.
- Branch / HEAD: `laptop-backup-2026-10-27` / `3377053`
- Network: **0 requests, 0 bytes**.
- Outcome access: **no association**. M5+ label counts are used only as source /
  cell inventory, never for a score.

## TL;DR — verdict

**NO-GO. Inconclusive, measurement-blocked — not a scientific negative.**

The first failing stage is `G1_mechanism`:

- **0 of 1,450 in-box CMT records carry a full focal tensor.** GCMT and GeoNet CMT
  store `rake` only (`213/213` and `1,237/1,237` have rake; `0` have strike+dip).
  Without strike/dip there is no double-couple moment tensor, hence no signed
  static ΔCFS on any real source-receiver pair.
- The local ingest parsers read the full upstream products but discard the tensor:
  `src/eqpred/ingest/cmt.py` parses the 12 NDK moment components to compute Mw and
  persists only `rake`; `src/eqpred/ingest/geonet_mt.py` persists only `rake1`.
  No raw NDK/CSV bytes are cached, so the tensor cannot be recovered offline.
- The availability clocks are **modelled, not archived**: GCMT `available_at` is
  month-start (median lag **16.51 d**, p90 **28.27 d**, only **19.7 %** within
  7 d); GeoNet CMT is origin + 7 d exactly (100 % exact 7 d, a model, not a
  first-report vintage). **0 %** of records carry an observed availability vintage.
- Even granting full tensors, the sample is thin: **17 M6+ CMT sources** in the box
  since 1990 (**15 independent**), **0** of them thrust; a generous upper bound
  gives **19** M6+ cell-source suppression episodes, **13** with ≥3 pre and ≥3 post
  small events, and only **6** not aftershock-tainted — below the 30-episode gate.
- The fixed target itself is underpowered: phase 0 measured **0.381** power at
  RR 2.0, below 0.80.

No AUC, Brier score, hit count or forecast win was computed. The hypothesis is
**not refuted**; it was not measurable with the local store.

## 1. Question and fixed target

> Before an independent Hikurangi M5+ first/mainshock within 7 days, do previously
> **demonstrably suppressed** receiver patches resume small-quake activity
> unusually early, compared with baseline recovery and a rotated-mechanism placebo?

Target unchanged: Hikurangi bbox `174.6–179.9 E`, `42.4–37.0 S`, **M5.0+**,
**next 7 days**, `LABEL_V2` first/mainshock, weekly cadence, ComCat label
catalogue, closure `window_end + 24 h ≤ ComCat frontier`.

Explicit non-hypotheses, frozen before the run:

- not an unsigned moment-distance feature (`Σ M0/r³` was already refuted in
  `docs/stress-transfer.md`);
- not a signed-CFS **level** without observed suppression;
- not a claim that a mechanism-labelled shadow is already a real stress shadow.

The design has two stages. **Stage A** (this run) is outcome-blind: mechanism
inventory, availability clocks, fixed cells, source counts, method calibration,
sign stability and the suppression upper bound. **Stage B** — the locked
retrospective M5+/7-day v2 association with a proper comparator — was allowed only
if every gate passed. It did not.

## 2. Local data audit (no downloads)

| source | rows | in box | coverage | tensor columns |
|---|---:|---:|---|---|
| `usgs.comcat` | 301,630 | 1,159 | 1964-01-01 → 2026-12-02 | n/a |
| `geonet.fdsn` | 163,362 | 64,806 | 1964-01-01 → 2026-12-02 | n/a |
| `gcmt.cmt` | 70,427 | 213 | 1978-09-22 → 2026-08-02 | `rake` only |
| `geonet.cmt` | 3,749 | 1,237 | 2003-11-24 → 2026-11-16 | `rake` only |

All four are local parquet files already in `data/raw/`; their SHA-256 values are
frozen in `protocol.json` and re-checked on every `--run` and `--verify`.

### 2.1 Focal tensor completeness

| frame | rows | rake | strike+dip | full tensor | full share |
|---|---:|---:|---:|---:|---:|
| GCMT in box | 213 | 213 | 0 | 0 | 0.0 % |
| GeoNet CMT in box | 1,237 | 1,237 | 0 | 0 | 0.0 % |
| all in-box CMT | 1,450 | 1,450 | 0 | 0 | 0.0 % |

`rake` alone does not define a double-couple: the same rake is compatible with
many strike/dip pairs and with both nodal planes. The canonical static method
therefore has **zero evaluable real source-receiver pairs**. This is a schema
blocker, not evidence that the earthquake occurs without a mechanism.

### 2.2 Availability clocks

| frame | n | median lag | p90 | max | share ≤7 d | exact 7 d |
|---|---:|---:|---:|---:|---:|---:|
| GCMT | 213 | 16.51 d | 28.27 d | 30.78 d | 19.7 % | 1.4 % |
| GeoNet CMT | 1,237 | 7.00 d | 7.00 d | 7.00 d | 100 % | 100 % |

Both are **modelled** clocks. GCMT is public by the first day of the following
month; GeoNet CMT is origin + 7 d. There is no stored first-report/product-version
stamp, so `observed_vintage_share = 0.0`. A 7-day card issued at `T` cannot use a
mechanism that became public after `T`, and a final CMT is not known at the event.
The retrospective may declare a modelled clock as a limitation, but it cannot
call it an archived vintage.

### 2.3 Candidate sources

Union of GCMT and GeoNet CMT, M5.0+, in box, 1990+, de-duplicated at 200 km / 2 d:

| item | value |
|---|---:|
| GCMT M5+ | 131 |
| GeoNet CMT M5+ | 89 |
| GeoNet rows matched to GCMT | 70 |
| union | **150** |
| GCMT-only / GeoNet-only | 61 / 19 |
| independent episodes (30 d / 100 km, causal) | **111** |
| thrust rake 45–135° | 29 |
| M6+ (independent) | **17 (15)** |
| M6+ thrust | **0** |

Only 61 of the 150 sources are from GCMT alone and therefore independent of the
GeoNet receiver catalogue; the GeoNet CMT and GeoNet FDSN arms are the same
network. A future primary test must either use the GCMT-only subset or declare the
shared-network dependence.

### 2.4 Fixed receiver cells

Three fixed latitude bands matching `eqpred.faults.SEGMENTS` Hikurangi patches.
Centroids are medians of 1990–2009 GeoNet M3.4+ training events; no outcome is
used. Small catalogue: GeoNet `GNS` magnitude ≥3.4, depth ≤70 km, causal 15 km /
3 d declutter.

| cell | centroid | small 1990+ | clean 1990+ | median 21 d | weeks ≥5 | aftershock-tainted |
|---|---|---:|---:|---:|---:|---:|
| `hikurangi_south` | 175.49 E, 40.98 S | 1,247 | 1,074 | 1 | 5.4 % | 5.3 % |
| `hikurangi_central` | 176.56 E, 39.85 S | 3,815 | 3,241 | 5 | 53.2 % | 7.0 % |
| `hikurangi_north` | 179.00 E, 37.76 S | 9,238 | 4,283 | 6 | 60.4 % | 15.1 % |

The south cell is too sparse for a 14-day pre/post suppression measurement in
most weeks; the north cell carries the most small events but also the most
aftershock contamination. That is a cell-level feasibility limit, not a result.

## 3. Frozen static signed-CFS method

The canonical method is a **point double-couple in a homogeneous full space** (not
Okada finite-fault, no free-surface correction):

- fault normal and slip vector from `(strike, dip, rake)` in local ENU, Aki &
  Richards convention;
- `M0 = 10^(1.5 Mw + 9.1)` N m, `M = M0 (n sᵀ + s nᵀ)`;
- full-space static displacement from the moment tensor, strain by central
  differences, stress with `μ = 30 GPa`, `ν = 0.25`;
- receiver traction: `t = σ n − (nᵀσn) n`, `τ = s·t`,
  `ΔCFS = τ + μ′ (nᵀσn)`, tension positive; `μ′ = 0.4` primary, 0.2–0.6 sensitivity;
- far-field window `10–100 km`, with `r ≥ 3 × source radius` (Brune, 3 MPa);
- suppression threshold `ΔCFS ≤ −0.10 bar` sustained ≥14 d;
- cumulative lookback 365 d, source availability gated at `T − 2 d` for GeoNet
  small events; mechanism availability handled separately.

Calibration for a M6.5 thrust source and an interface receiver:

| distance | τ (bar) | σn (bar) | ΔCFS (bar) |
|---:|---:|---:|---:|
| 30 km | 0.2003 | −0.0757 | **0.1700** |
| 50 km | 0.0433 | −0.0164 | 0.0367 |
| 100 km | 0.0054 | −0.0020 | 0.0046 |

The inverse-cube check over 20/40/80 km is **1.00001**. The distance at which
|ΔCFS| falls below 0.10 bar is M5.5 **11 km**, M6.0 **19.9 km**, M6.5 **35.8 km**,
M7.0 **63.1 km**. A 0.10-bar shadow is therefore a *near-field, M6+* measurement;
M5.x sources contribute mainly by stacking, which the static tensors cannot
resolve here.

### 3.1 Sign stability (synthetic calibration)

With no real tensors, sign stability can only be calibrated on canonical sources.
Receiver strike ±20°, dip ±10°, rake ±20°, `μ′` 0.2/0.6, `ν` 0.20/0.30, and source
location ±10 km horizontal / ±5 km vertical:

| source | base ΔCFS (bar) | perturbations | sign-stable | share |
|---|---:|---:|---:|---:|
| thrust | +0.574 | 16 | 15 | **0.9375** |
| strike-slip | +0.218 | 16 | 15 | **0.9375** |
| normal | −0.025 | 16 | 12 | **0.7500** |

Mean **0.875**, below the predeclared 0.90 gate — even before real location and
plane errors are added. The opposite receiver rake flips the thrust and
strike-slip signs. This is a method calibration, not a real-pair result; the real
evaluable pair count is **0**.

### 3.2 Rotated-mechanism placebo

A single angle-preserving vertical rotation preserves the moment norm and source
location/distance. For the M6.5 thrust at 20 km:

| rotation | ΔCFS (bar) | same sign | |ratio| |
|---:|---:|---|---:|
| +45° | 0.371 | yes | 0.647 |
| +90° | 0.163 | yes | 0.284 |
| +180° | −0.553 | **no** | 0.964 |
| +270° | −0.320 | **no** | 0.558 |

The four-angle sweep agrees on sign 50 % of the time. The +90° single placebo is
therefore a real perturbation of magnitude, not a guaranteed sign flip; the
protocol would report both the +90° result and the sweep. This placebo was **not**
applied to real pairs because there are none.

## 4. Suppression, recovery and comparator (frozen, not executed)

- **Demonstrated suppression** requires **both** a negative CFS (`≤ −0.10 bar`) and
  an observed small-quake count `≤ 0.5 ×` the trailing 2-year same-cell rate, with
  ≥3 expected events and a one-sided Poisson `p ≤ 0.05`.
- **Reopening** requires the patch to remain in negative CFS while its 7-day count
  is `≥ 2 ×` the suppressed rate, with ≥3 observed events and `p ≤ 0.05`;
  episode age is days since suppression onset, and "unusually early" is frozen at
  `≤ 21 d`.
- **Comparator**: the same selection applied to non-pre-mainshock episodes,
  matched on cell, episode age, small-event count and time since the last M5+;
  separate pre/post windows; a count/clustering-controlled null preserving
  per-cell weekly counts and aftershock decluttering; a single +90° rotated
  mechanism with identical source location/distance.
- **Aftershock rule**: a window within 30 d / 100 km of a prior M5+ is excluded;
  no forecast win may be claimed on the source event's own aftershocks.

None of these definitions was applied to an outcome. No cell was selected for
suppression, so no ordinary mean reversion can be mistaken for reopening.

## 5. Gates and the quantified stopping stage

| gate | criterion | value | verdict |
|---|---|---|---:|
| G1 mechanism | ≥90 % of candidate sources have full strike/dip/rake | **0.0 %** | **fail** |
| G2 availability | ≥90 % have an observed (not modelled) vintage, median lag ≤7 d | **0.0 % vintage; 16.51 d GCMT lag** | **fail** |
| G3 sign/precision | ≥100 evaluable pairs and ≥90 % sign stability | **0 pairs** | **fail** |
| G4 suppression | ≥30 independent observed suppression episodes | **0 signed / 0 observed** | **fail** |
| G5 comparison | ≥90 % of cases have a computable placebo/null | **0.0 %** | **fail** |
| G6 sample | ≥30 eligible pre-mainshock windows | **0** | **fail** |

**First failing stage: `G1_mechanism` — focal tensor availability.** The independent
blockers are G1, G2, the suppression/sample upper bound, and target power:

- G4 upper bound: 19 M6+ cell-source episodes; 13 with ≥3 pre and ≥3 post small
  events; **6** not aftershock-tainted; 10 aftershock-tainted; **0** signed.
- Phase 0 target power at RR 2.0 is **0.381**, below 0.80; the minimum detectable
  effect at q = 0.10 is RR **2.81** over the full 37-year record.

Because G1 fails, no association statistic was computed. The output has
`"association": null`, `association_attempted: false`,
`forecast_diagnostic_run: false`.

## 6. Negative or inconclusive?

**Inconclusive.** The local store cannot form a signed static CFS, cannot certify
an as-available mechanism, and has too few independent M6+ sources to populate 30
suppression episodes. That is a measurement blocker, not evidence that stress
shadows do not exist or that the reactivation hypothesis is false. The contested
observational status of stress shadows (Felzer & Brodsky, `10.1029/2004JB003277`)
is unchanged by this audit.

Two things this run does establish locally:

1. The **Hikurangi box is not a shallow-megathrust mechanism population** at the
   CMT level: 0 of 17 M6+ CMT events are thrust (rake 45–135°), and only 29 of 150
   M5+ CMT events are thrust. A stress-shadow test that assumes an interface
   source class has almost no M6+ sources.
2. The **north cell dominates** both the small-quake budget and aftershock
   contamination; the south cell is too sparse for a 14-day measurement in most
   weeks.

## 7. What a v2 would need

1. **Persist the full tensor and plane.** Re-ingest the upstream products with
   `strike1/dip1/rake1` and `strike2/dip2/rake2` (GeoNet CMT CSV) and the six NDK
   moment components (GCMT), plus the product/version timestamp. This is a
   connector change, not a new data source; it still requires a download, which
   v1 deliberately did not do.
2. **Archive first availability, not a model.** Keep the first product/version
   stamp per event and use it as the as-available clock; do not substitute
   month-start or origin + 7 d.
3. **Use a mapped interface or declare the proxy.** The three latitude bands are a
   map-view proxy. A Slab2-style grid (not in the checkout) would make the
   receiver plane a mapped interface; otherwise keep the proxy label explicit.
4. **Raise the source budget.** A longer catalog, a lower-magnitude mechanism
   source with a measured completeness correction, or cumulative stacking of
   M5+ tensors is needed before 30 independent suppression episodes are credible.
   The present M6+ arm has 15 independent episodes and 0 thrust.
5. **Only then** run the locked retrospective: strict non-overlapping 7-day
   windows, three separate clocks (occurrence, availability, closure), the
   predeclared comparator and proper scores. The 1990–2026 era is reused, not a
   pristine holdout; report that explicitly.

## 8. Files and reproduction

| item | path |
|---|---|
| script (pure functions + `--emit-protocol` / `--run` / `--verify`) | `scripts/research/hikurangi7_stress_shadow_reactivation_v1.py` |
| tests (27, hermetic) | `tests/test_hikurangi7_stress_shadow_reactivation_v1.py` |
| protocol | `data/eval/research/hikurangi7_stress_shadow_reactivation_v1/protocol.json` |
| protocol file hash | `…/protocol.sha256` |
| headline run | `…/runs/20261203T111322Z-3377053/` |
| results | `…/results.json` |
| human summary | `…/summary.md` |
| gates | `…/gates.csv` |
| mechanism inventory | `…/mechanism_completeness.csv` |
| availability clocks | `…/availability.csv` |
| cells | `…/cells.csv` |
| method calibration | `…/method_calibration.csv` |
| sign stability | `…/sign_stability.csv` |
| rotated placebo | `…/rotated_placebo.csv` |
| suppression upper bound | `…/suppression_upper_bound.csv` |
| executed log | `…/execution.log` |
| verification log | `…/verification.log` |
| input/code manifest | `…/manifest.json` |
| output hashes | `…/checksums.json` |
| test receipts | `…/logs/tests_red.log`, `…/logs/tests_green.log` |

```bash
# tests
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_stress_shadow_reactivation_v1.py -q
# protocol (refuses to overwrite a different declaration)
.venv/Scripts/python.exe scripts/research/hikurangi7_stress_shadow_reactivation_v1.py --emit-protocol
# audit (verifies protocol and input hashes; writes a new run directory)
.venv/Scripts/python.exe scripts/research/hikurangi7_stress_shadow_reactivation_v1.py --run
# verify the latest run (hash + fail-closed invariants)
.venv/Scripts/python.exe scripts/research/hikurangi7_stress_shadow_reactivation_v1.py --verify
```

`--verify` prints, and requires, all of: association not attempted; forecast
diagnostic not run; gates not all passed; full tensor share zero; no association
payload; protocol hash recorded; first failed gate recorded; every output
checksum matches.

## 9. Limitations

- The static kernel is a **point double-couple in a homogeneous full space**; it
  has no free surface, no finite-fault rupture, no topography and no 3-D velocity
  structure. It is a feasibility kernel, not a forecasting model.
- The kernel was validated on analytic invariants (symmetry, zero trace, 1/r³
  decay, nodal-plane invariance, rotation covariance), **not** cross-checked
  against Okada or Coulomb 3.3. Absolute CFS values carry that model uncertainty.
- The `10–100 km` window and `r ≥ 3 radii` are declared, not validated against a
  real strain field. At 100 km a M6.5 source gives only 0.0046 bar.
- The three latitude bands are a **map-view proxy**, not a mapped megathrust
  segmentation; no Slab2 grid exists in the checkout.
- GeoNet stores longitudes east of 180° as negative. The issued Hikurangi box ends
  at 179.9° E, so those events are outside the box by definition; they are not
  silently deleted from an east-extending box. A future box change must handle the
  sign convention explicitly.
- GeoNet CMT and GeoNet FDSN are the same network; only the 61 GCMT-only sources
  are independent of the receiver catalogue.
- M5+ counts used for source/cell inventory and aftershock tainting are raw ComCat
  M5+ in the box; the target label is declared `LABEL_V2`, but no v2 association
  was built. Phase 0 already documented the mixed magnitude basis and incomplete
  cross-catalogue capture. This audit does not re-certify the label.
- The 1990–2026 era is reused. Nothing here is a pristine holdout.
- A modelled availability clock is not an archived vintage; every v2 must keep
  that distinction.
