# Hikurangi-7 transfer feasibility — Japan / Chile / NZ leave-one-region audit (v1)

**Status: research-only feasibility audit. No model was fitted, no forecast was
scored, no card/model/recipe/ledger/schedule was touched, nothing was downloaded
and no branch was switched or committed.** Every input is a local parquet or JSON
file already in the checkout.

- Audit version: `hikurangi7-transfer-feasibility-v1`
- Protocol: `data/eval/research/hikurangi7_transfer_feasibility_v1/protocol.json`
  (SHA-256 `6fb0e260b56383acd4bac6d85aeee84ba91af336c09acbdb6454ea2c0856f393`,
  declared before the first run)
- Final run: `data/eval/research/hikurangi7_transfer_feasibility_v1/runs/20261203T034813Z-3377053e/`
  (`results.json` SHA-256 `da1fd69f16b3835d83b331778d67db0e6516fa839eaeaf53cabead4b0d9a5e03`)
- Tests: `tests/test_hikurangi7_transfer_feasibility_v1.py`, **18 passed**
  (`tests_red.log` records the first pre-fix run: 3 failed; `tests_green.log`)
- Branch / HEAD: `laptop-backup-2026-10-27` / `3377053`
- Network: **none**. Bytes downloaded: **0**.

## TL;DR — verdict

**NO-GO for a powered Japan/Chile/NZ transfer study of the fixed Hikurangi
M5+ / 7-day first-mainshock target.** Two blockers, either sufficient:

1. **Power.** A Hikurangi-scored transfer test has the same score region and the
   same **135 positive windows / 129 independent episodes / 142 M5+ mainshocks in
   37 years** as the phase-0 target. Training on Japan and Chile adds no Hikurangi
   positives. Phase 0 already measured **MDE RR 2.81** at q = 0.10 and **38 %
   power at RR 2.0**. A transfer model would therefore have to produce an
   unusually large effect (RR ≥ 2.81) to clear the same gate; the only recorded
   Japan↔Chile transfer result is a mean Brier gain of 0.003, nowhere near that.
2. **Comparable class size.** A shallow-megathrust proxy (depth ≤ 70 km + GCMT
   rake 45–135°) leaves **14 Hikurangi positives in 1,926 weeks (0.73 %)** — 10.4 %
   of the fixed target's 135 — and **0 Hikurangi M6+ thrust first/mainshocks** in
   the GCMT record (1 in GeoNet CMT since 2003). Japan and Chile have hundreds.
   There is no comparable Hikurangi arm to transfer into.

The dilemma is definitional: using the fixed all-depth box for all three regions
is mechanically comparable but is **not a megathrust class** (Hikurangi C1 mixes
back-arc, forearc and slab events); using the depth+rake class is physically
closer but leaves only 14 Hikurangi positives. No local definition is both
comparable and populated.

The idea is **partially covered, not genuinely untested**: `data/eval/transfer.json`
already holds a Japan↔Chile 30-day / M6 raw-window transfer run, and
`data/eval/widenet.json` already holds a Japan+Chile M5+ / 7-day persistence foil.
The Hikurangi leg, the M5+ / 7-day horizon, the v2 first-mainshock label and the
shallow-megathrust definition are untested — but the first two facts above make
that untested combination a poor next experiment.

**Feasible variant, if the question is changed:** a matched-area (~500 km)
segment design on Japan/Chile, Mw-homogeneous, M6+ or Mw 5.5+, long horizon, with
Hikurangi as a descriptive holdout. That is a mechanism-transfer diagnostic, not
a test of the fixed target. It requires a target/box change and Jaan's approval.

## 1. What was audited

| item | value |
|---|---|
| target | Hikurangi bbox `174.6–179.9 E`, `42.4–37.0 S`, M5.0+, 7 days, `LABEL_V2` |
| fixed-target reference | `docs/hikurangi7-phase0.md` (1,926 windows, 135 positives, 129 episodes) |
| comparable era | `1990-01-01` → ComCat frontier `2026-12-02T23:47:31Z` (37 years) |
| classes counted | C1 box M5+ all depths; C2 C1 + depth ≤ 70 km; C3 C2 + GCMT rake 45–135°; C3-M6 C3 at M6+; GCMT-only Mw floors |
| label | `decluster_causal_v2` (200 km / 10 d + Uhrhammer scaling), parents from the whole catalog above the floor |
| issue clock | one 7-day window every 7 days, `[T, T+7d)`, graded only when `end + 24 h ≤ frontier` |
| validation | the Hikurangi C1 count reproduces phase-0 **exactly**: 1,926 / 135 / 129 / 142 |

The audit deliberately does **not** use the existing `transfer.py` label (raw
`_window_hits`, no declustering, 30 d, M6): that is not a first/mainshock label.
It re-derives the v2 label so the Hikurangi arm is the certified phase-0 target.

## 2. Local catalog inventory

Only these local files were read. The Japan and Chile FDSN pulls are **strict
subsets of the global ComCat** for the same window (0 FDSN-only IDs; 4 and 7
ComCat-only recent rows respectively), not independent national catalogs.

| source | rows | coverage | bytes | SHA-256 (first 16) |
|---|---:|---|---:|---|
| `usgs.comcat` | 301,630 | 1964-01-01 → 2026-12-02 | 16,298,063 | `3ca0f4f14e40454a` |
| `usgs.comcat.versions` | 58,543 | version stamps 2013-02 → 2026-11 | 1,442,542 | `67167d1fc7344f8d` |
| `gcmt.cmt` | 70,427 | 1976-01-01 → 2026-10-12 | 2,695,433 | `d39408ae4f0ee8b1` |
| `geonet.fdsn` | 163,362 | 1964-01-01 → 2026-12-02 | 5,211,971 | `27e051ee427825d8` |
| `geonet.cmt` | 3,749 | 2003-08-21 → 2026-11-21 | 171,490 | `ceafdc1d5af810f1` |
| `fdsn.japan` | 3,744 | 2016-01-01 → 2026-11-27 | 260,647 | `838510479a327edb` |
| `fdsn.chile` | 2,986 | 2016-01-02 → 2026-12-01 | 221,817 | `674b5858103b789f` |

There is **no JMA, CSN or other independent Japan/Chile national catalog
locally**. Hikurangi has GeoNet as an independent cross-check; Japan and Chile do
not. That asymmetry matters: the Hikurangi label adjudication could compare two
catalogs, but no equivalent completeness check is possible for the two training
regions without a download (out of scope).

## 3. Exact counts by region and era

### 3.1 1990–2026 summary

`C1` = fixed target (M5+, all depths, v2 first/mainshock). `C2` = depth ≤ 70 km.
`C3` = C2 + GCMT rake 45–135°. Weekly figures are non-overlapping 7-day windows,
1,926 per region.

| region | area (Mkm²) | area vs Hikurangi | M5+ 1990+ | C1 mains | C1 positives / rate | C2 positives / rate | C3 positives / rate | C3 M6+ positives |
|---|---:|---:|---:|---:|---|---|---|---:|
| **Hikurangi** | 0.272 | 1.00 | 241 | 142 | **135 / 7.01 %** | 84 / 4.36 % | **14 / 0.73 %** | **0** |
| Japan | 2.797 | 10.28 | 3,311 | 1,079 | 808 / 41.95 % | 626 / 32.50 % | 347 / 18.02 % | 69 |
| Chile | 2.938 | 10.80 | 2,619 | 1,287 | 940 / 48.81 % | 506 / 26.27 % | 233 / 12.10 % | 55 |

The C1 Hikurangi row is the phase-0 target exactly. The C2/C3 rows shrink
Hikurangi's positives by 38 % and 90 % respectively, while Japan and Chile remain
large. That is the class-size gap in one table.

### 3.2 Event counts per era

v2 first/mainshocks, not raw events. GCMT starts in 1976, so C3 is 0 before
1976 by construction, not because no thrust event occurred.

| region | era | C1 M5+ mains | C3 shallow-thrust mains | C3 M6+ thrust mains |
|---|---|---:|---:|---:|
| Hikurangi | 1964–1975 | 18 | 0 | 0 |
| Hikurangi | 1976–1989 | 55 | 1 | 0 |
| Hikurangi | 1990–1999 | 32 | 4 | 0 |
| Hikurangi | 2000–2009 | 41 | 4 | 0 |
| Hikurangi | 2010–2019 | 43 | 4 | 0 |
| Hikurangi | 2020–2026 | 26 | 2 | 0 |
| Japan | 1964–1975 | 311 | 0 | 0 |
| Japan | 1976–1989 | 639 | 113 | 22 |
| Japan | 1990–1999 | 362 | 96 | 21 |
| Japan | 2000–2009 | 331 | 150 | 31 |
| Japan | 2010–2019 | 191 | 72 | 10 |
| Japan | 2020–2026 | 195 | 81 | 11 |
| Chile | 1964–1975 | 264 | 0 | 0 |
| Chile | 1976–1989 | 627 | 51 | 15 |
| Chile | 1990–1999 | 346 | 45 | 16 |
| Chile | 2000–2009 | 355 | 81 | 15 |
| Chile | 2010–2019 | 315 | 65 | 14 |
| Chile | 2020–2026 | 271 | 73 | 11 |

Totals over 1964–2026: C1 mains Hikurangi 215 / Japan 2,029 / Chile 2,178;
C3 mains 15 / 512 / 315; C3 M6+ 0 / 95 / 71.

### 3.3 GCMT-only homogeneous catalog (independent of ComCat)

GCMT gives a single Mw scale and a mechanism for every event. Filtering to
depth ≤ 70 km and rake 45–135°, then applying the same v2 declustering:

| floor | Hikurangi raw / 1990+ mains | Japan raw / 1990+ mains | Chile raw / 1990+ mains | Hikurangi 1990+ weekly positives |
|---|---:|---:|---:|---:|
| Mw 5.0+ | 15 / 12 | 1,298 / 399 | 898 / 284 | 12 (0.62 %) |
| Mw 5.5+ | 6 / 4 | 530 / 174 | 353 / 111 | 4 (0.21 %) |
| Mw 6.0+ | **0 / 0** | 162 / 56 | 131 / 42 | 0 |

`raw` is 1976–2026; `mains` is the 1990–2026 common era. GCMT-only mainshock
counts differ from the ComCat-matched C3 counts because GCMT is its own catalog
with different completeness. The Hikurangi result is robust either way:
**13 Mw 5.0+ and 4 Mw 5.5+ shallow-thrust first/mainshocks all-time (12 and 4
since 1990), and no Mw 6.0+ event at all.**

A best-case local cross-check, GeoNet CMT joined to GeoNet FDSN depth
(2003–2026), gives Hikurangi **12 raw / 7 first-mainshocks at Mw 5.0+**, 5 / 3 at
Mw 5.5+, and 1 / 1 at Mw 6.0+. Even the local network's mechanism catalog does
not produce a testable Hikurangi M6+ arm.

## 4. Comparability gaps

### 4.1 Catalog independence

`fdsn.japan` and `fdsn.chile` are convenience slices of USGS ComCat, not
independent catalogs: 3,744/3,744 and 2,986/2,986 shared IDs, zero FDSN-only
events. No JMA/CSN file is present. Therefore:
- a Japan/Chile completeness cross-check like the GeoNet-vs-ComCat label audit is
  impossible locally;
- the only common catalog for all three regions is ComCat, whose M4.5 floor and
  magnitude-type mix are not under our control.

### 4.2 Era coverage

Hikurangi ComCat is effectively absent before 1974 (2 events in 1974, 19 M5+ in
1964–1975) and thin before 1990. Its 1964–1975 weekly hit rate is 2.7 %, versus
6–8 % from 1990 on — an incomplete-catalog signature, not a quiet Earth.
Japan/Chile have a usable 1974–1989 extension that Hikurangi does not. The common
era is **1990–2026 (37 years)**. Hikurangi has only **5 of 37 years with ≥ 10
M5+** and a median of **4.0 M5+/year**; Japan and Chile have ≥ 10 every year.

### 4.3 Box scale and base rate

The existing "Japan" and "Chile" boxes are **10.3× and 10.8× the Hikurangi
area** (2.80 and 2.94 Mkm² vs 0.272 Mkm²). Event density per Mkm² is similar
(886 / 1,184 / 891 M5+ per Mkm² 1990+), so the count difference is mostly
geometry. But the label prevalence is not comparable: **7.0 % vs 42.0 % vs
48.8 %** weekly. A classifier trained on country-sized Japan/Chile boxes learns a
prior that is 6–7× wrong for Hikurangi.

A matched-area design is arithmetically possible: one Hikurangi-area box would
contain about **322 Japan / 243 Chile / 241 Hikurangi M5+** (1990+), so segment
counts could be equalised. That requires new segment boundaries (and ideally
trench/slab geometry, which is not stored locally), changes the defined region,
and leaves only **one Hikurangi segment** for the held-out fold.

### 4.4 Mechanism / shallow-megathrust definition

The only local mechanism class is GCMT rake (plus GeoNet CMT for NZ). At the
fixed M5+ box:

| region | shallow M5+ first/mainshocks | GCMT-matched | GCMT thrust | thrust share |
|---|---:|---:|---:|---:|
| Hikurangi | 133 | 85 (64 %) | **15** | 11 % of mains |
| Japan | 1,474 | 802 (54 %) | 512 | 35 % |
| Chile | 1,043 | 550 (53 %) | 315 | 30 % |

At M6+: Hikurangi **0/16** shallow first/mainshocks are GCMT thrust; Japan 95/190,
Chile 71/135. The fixed Hikurangi box is **not a shallow-megathrust population**:
it contains the back-arc/Taupo normal-fault regime, forearc strike-slip, and deep
slab events. A depth+rake proxy therefore does not define a comparable class; a
real interface model (Slab2-style) is not in the checkout.

### 4.5 Magnitude basis

Moment-magnitude share of M5+ in 2020–2026: **Hikurangi 52.8 %, Japan 76.3 %,
Chile 93.9 %**. At the 5.0 floor, 26.7 % of Hikurangi M5+ sit exactly at 5.0 (label
audit). A 5.0 `mb` is not a 5.0 `mww`; the same floor selects different physical
event sizes in each region. The label audit's Mw-only Hikurangi variant gives
**5.27 %** weekly positives, not 7.07 % — a different target. GCMT Mw is complete
enough only above ~M5.5, so an Mw-harmonised M5+ class is not available either.

### 4.6 Magnitude completeness

ComCat carries M4.5+ globally, so maximum-curvature Mc is **floor-limited at 4.5
in every modern era**; the M5 floor is above the inclusion floor, but a true Mc
cannot be estimated. The M5+/M4.5+ ratio is 0.18–0.30 for Hikurangi, consistent
with b ≈ 1 but not a completeness certificate. `b_mle` swings 0.80–1.45 across
Hikurangi eras, as expected from magnitude-type mixing and catalog changes. GeoNet
gives a true Mc of ~3.5–3.7 for Hikurangi but on a different (`GNS`) scale, so it
cannot be used to certify the ComCat M5 label.

### 4.7 Issue-time availability

- **No observed first-report archive for M5+.** ComCat raw stores a uniform 48 h
  lag for most M5–6; `load_comcat` replaces it with a magnitude-dependent model
  (24 h for M5–5.9, 12 h for M6–6.9, 6 h for M7–7.4, 3 h for M7.5+). Both are
  models; the raw and modeled values disagree.
- **Version coverage is sparse:** 64/331 Hikurangi (19.3 %), 339/4,893 Japan
  (6.9 %), 254/3,974 Chile (6.4 %) M5+ events have any version record. The
  versions file starts in 1990 in event time and 2013 in version-stamp time.
- **Mechanisms lag:** GCMT `available_at` is month-start in this store; observed
  lag median **15.2 d**, p90 **27.4 d**, max **31 d**. A 7-day card issued at T
  cannot use the mechanism of an event in the last two to four weeks.
- **Feature-store trap:** `n_fdsn_japan_m45_7d` and `n_fdsn_chile_m45_7d` are
  exactly **0 for all 18,993 pre-2016 rows**, not missing. A transfer model using
  them learns a fake 52-year quiet era. `b_fresh_japan_90d` is correctly NaN
  before 2000; `cmt_japan_n90` is zero-filled before 1976.
- The phase-0 `end + 24 h` closure rule is the declared workaround and applies
  equally to all three regions. It is acceptable for a retrospective audit; it
  does not certify a live M5 card.

### 4.8 Label-definition mismatch with the existing transfer run

`src/eqpred/eval/transfer.py` uses `_hits = _window_hits` (any event in the box,
aftershocks included), `HORIZON_DAYS = 30`, and `BOX_MAG["japan"/"chile"] = 6.0`.
`widenet.py` uses the same raw window hits at M5.0 / 7 days. Neither uses
`decluster_causal_v2`. The fixed Hikurangi label is v2 first/mainshock, M5.0,
7 days, all depths. The existing runs are therefore not label-compatible with
the proposed experiment.

## 5. Novelty / coverage ledger

| item | exists? | what it actually is |
|---|---|---|
| Roadmap #13 "Transfer test" | text only | "Train on Japan / Chile, issue on NZ (or the reverse)." No NZ leg in code. |
| `data/eval/transfer.json` | **yes** | Japan↔Chile only, 30 d, M6, raw window hits, residual-over-ETAS tree on unconventional drivers, train ≤2018 / holdout 2019+. 2 pairs; 1 beat ETAS (Chile→Japan); mean Brier 0.24531 vs ETAS 0.24847 (prior recorded result, not re-scored here). No uncertainty, no NZ. |
| `src/eqpred/eval/transfer.py` | yes | `PAIRS = (("japan","chile"), ("chile","japan"))`; `script_has_hikurangi_pair = false`. |
| `data/eval/widenet.json` | **yes** | Japan+Chile **M5+ / 7 d** union persistence foil: 85.96 % hit rate, **information gain 0.0**, alarm 85.96 % of the time. Not a transfer model. |
| `transfer_japan_chile_m5` feature | yes | Prior 7-day Japan/Chile M5+ union as one column in fresh-shock scoring; no cross-region model. |
| Ranked strategies | 102 | 0 with "transfer" in the name. |
| Runnable idea builders | 33 | 0 with "transfer" in the name. |
| `docs/research.md` transfer entries | 4 mentions | AI-era sweep, lab-to-field acoustic (different), two GRACE multi-region entries. No Japan/Chile→NZ transfer result. |
| Japan/Chile→NZ, M5+, 7 d, v2, shallow-thrust | **no** | genuinely untested — and the counts above say it is not a viable powered test. |

So the roadmap idea is **partially covered**: its Japan↔Chile half has been run
once at a different horizon, floor and label; its Hikurangi half has not. A new
proposal must explicitly distinguish itself from `transfer.py` and `widenet.py`,
and cannot claim novelty for the Japan↔Chile 30 d / M6 version.

## 6. Feasibility gate

| criterion | result | evidence |
|---|---|---|
| power ≥ 80 % at RR ≤ 2.0 on the Hikurangi score region | **FAIL** | phase-0: 135/1,926, MDE RR 2.81 at q = 0.10, power 0.381 at RR 2.0; training size does not add Hikurangi positives |
| ≥ 100 comparable shallow-megathrust Hikurangi first/mainshocks | **FAIL** | C3: 14 positives 1990+ (10.4 % of the fixed target); GCMT Mw 5.0: 13 mains; Mw 6.0: 0; GeoNet CMT Mw 5.0: 7 |
| ≥ 20 common years after coverage breaks | pass | 1990–2026 = 37 years, but Hikurangi has 5/37 years ≥ 10 M5+ and a median 4.0/year |
| issue-time availability declared and equal across regions | conditional pass | modelled 24 h (ComCat) / 24 h (GeoNet) with phase-0 `end+24 h` closure; no M5 revision archive |
| not already covered at the same region/horizon/label | pass | Japan↔Chile 30 d/M6 exists; Hikurangi M5+/7 d/v2/shallow-thrust does not |

**Overall: NO-GO.** Blockers: `power`, `class_size`.

A leave-one-region-out 3-fold does not rescue it: the Japan fold (808 positives)
and Chile fold (940) are powered, the Hikurangi fold (135) is not. An average
across folds would be dominated by the two large folds and would not answer the
Hikurangi question. Reporting the Hikurangi fold alone returns to the phase-0
ceiling.

## 7. What would change the verdict

1. **Matched-area segment design, different target.** Tile Japan and Chile into
   Hikurangi-area (~500 km) segments, use a homogeneous Mw floor (M6+, or Mw 5.5+
   with a declared GCMT completeness correction), and score segment-level
   transfer. Hikurangi becomes one descriptive held-out segment, not a powered
   validation. This is a new diagnostic, not the fixed target.
2. **A real interface model.** A Slab2-style depth-to-interface grid (not in the
   checkout) would let C3 become an actual megathrust class rather than a
   depth+rake proxy. It would still leave Hikurangi with too few M6+ thrust
   events; it mainly improves the Japan/Chile side.
3. **Accept the fixed target cannot be powered.** If the question stays
   "Hikurangi M5+ in 7 days", phase-0's conclusion stands. A transfer study is
   not a way around it; it is a different question wearing the same target's
   clothes.
4. **Do not** run a country-box Japan/Chile→NZ transfer and report an aggregate
   Brier as Hikurangi evidence. The base rates differ by 6–7× and the Hikurangi
   arm is 10 % of the comparable class; such a number would be a composition
   artefact.

## 8. Files and reproduction

| item | path |
|---|---|
| script (pure functions + `--run`) | `scripts/research/hikurangi7_transfer_feasibility_v1.py` |
| tests (18, hermetic) | `tests/test_hikurangi7_transfer_feasibility_v1.py` |
| protocol | `data/eval/research/hikurangi7_transfer_feasibility_v1/protocol.json` |
| final run | `data/eval/research/hikurangi7_transfer_feasibility_v1/runs/20261203T034813Z-3377053e/` |
| results | `…/results.json` (40,945 bytes) |
| per-era counts | `…/region_era_counts.csv` |
| GCMT counts | `…/gcmt_counts.csv` |
| inventory + hashes | `…/inventory.csv` |
| input/output checksums | `…/checksums.json` |
| executed log | `…/execution.log` |
| invariant check | `…/verification.log` (11/11 PASS) |
| test receipts | `…/tests_red.log`, `…/tests_green.log` |

```bash
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_transfer_feasibility_v1.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_transfer_feasibility_v1.py --emit-protocol
.venv/Scripts/python.exe scripts/research/hikurangi7_transfer_feasibility_v1.py --run
.venv/Scripts/python.exe scripts/research/hikurangi7_transfer_feasibility_v1.py --verify
```

`--emit-protocol` refuses to overwrite a different declaration; `--run` verifies
the protocol hash, reads only local parquet/JSON, and writes a new run directory.
No model fit, no forecast score, no network, no schedule or frozen-artifact
change.
