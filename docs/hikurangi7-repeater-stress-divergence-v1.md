# Hikurangi-7 repeater stress divergence — measurement gate (v1)

**Status: research only. Test 2 of 2. NO-GO at the predeclared measurement gate;
no forecast association was computed.** Nothing here is a forecast, a precursor
claim, or a scientific null. No card, recipe, model, issued ledger or schedule was
touched; nothing was committed or pushed; no branch was switched; `src/` was not
modified.

- Audit version: `hikurangi7-repeater-stress-divergence-v1`
- Protocol: `data/eval/research/hikurangi7_repeater_stress_divergence_v1/protocol.json`
  (SHA-256 `657f3f6f03c9acd448b08bbded080449c144b47b59d75ee07e1a1b8677330dab`,
  written before any waveform measurement; `--run` refuses a mutated protocol)
- Amendments: `…/protocol_amendments.json` (one implementation correction, read with the result)
- Headline run: `…/runs/20261203T095744Z/`
- Earlier runs kept append-only: `…/runs/20261203T094404Z/`, `…/runs/20261203T094917Z/`, `…/runs/20261203T095237Z/`, `…/runs/20261203T095602Z/`
- Tests: `tests/test_hikurangi7_repeater_stress_divergence_v1.py`, **10 passed**
  (`…/logs/tests_red.log` = module absent, 10 failed; `…/logs/tests_green.log`)
- Branch / HEAD: `laptop-backup-2026-10-27` / `3377053`
- Network: **42 requests, 18,829,590 bytes (17.96 MiB)**, all receipted; the only
  large item is the 14.38 MB open-access thesis that contains the family table.
- Outcome access: **false**. The code asserts `outcome_access: false`; no label,
  ledger, card, prediction or M5+ event file was opened.

Test 1's negative was not carried into this test. Test 1 did not prove its
aftershock-free negatives were matched ordinary swarms, so this design does not
use that claim; it asks only whether the two-family source measurement exists.

---

## 1. Question and fixed target

> Before a Hikurangi M5+ first/mainshock within 7 days, does the stress-drop proxy
> of two close, independently pre-established repeating-earthquake families move
> in opposite directions relative to each family's trailing baseline, more than
> equally close matched control pairs or ordinary swarms?

Target unchanged: Hikurangi bbox `174.6–179.9 E`, `42.4–37.0 S`, **M5.0+**,
**next 7 days**, `LABEL_V2` first/mainshock, weekly cadence, ComCat label
catalogue. The predictor side is a measurement, not a fitted model. A prospective
use is additionally gated on data latency: the archive answers at ≥2.0 days old
(`docs/hikurangi7-intake-v1.md`), so only measurements through `T−2 d` could feed
a card issued at `T`; this retrospective pilot does not test that latency.

The measurement chain has two prior links that must be true before any outcome
join: (i) the families are real repeaters on a common source-to-station path, and
(ii) their relative source corner frequencies and moments are recoverable well
enough to form a repeatable stress-drop proxy. This audit tests only those links.

## 2. Local cache audit (outcome-blind)

| item | value |
|---|---:|
| genuine repeater-family tables cached in `data/` before this work | **0** |
| family-like filename hits (all false positives) | 3 (an archive JSON and two wget/vim files) |
| cached MiniSEED files / distinct events / events at >1 station | 541 / 56 / 50 |
| cached event snippets that are repeats of one source | **0** (one snippet per event; no repeated source) |
| continuous cached waveforms | 168 files, 6 stations × 28 days, **HHZ only**, 2026 days 307–334 |
| GeoNet box M3.0–<4.5 rows (1964–2026) | 61,919 |
| exact rounded-location groups with ≥3 events | 104 (largest 9) — **not** families; aftershocks and 0.01° rounding mix |

The cache cannot identify a repeater family: it contains neither a family table
nor multi-epoch waveforms of the same source. Catalog proximity is not a
substitute; a group of events at one rounded epicentre is usually an aftershock
sequence.

The only usable family source is published and independent of outcome: the
Raukumara Peninsula catalogue of Hughes, Chamberlain, Townend & Thomas (2021),
G-Cubed 22, e2021GC009670. The publisher's supporting information returned
**HTTP 403** (Wiley/Cloudflare) and the ESSOAR preprint mirror also **403**; the
open-access VUW thesis (DOI `10.26686/wgtn.17148299.v1`) contains Table C.1 with
family name, GeoNet event ID, magnitude and relative location and was retrieved
instead (14,378,973 bytes, SHA-256 `2e843936…f4d`). The paper PDF was also kept
(4,111,536 bytes, SHA-256 `f3bb8ded…52f5`).

Parsed table: **66 family-name tokens, 174 event IDs**. The PDF column layout
drifts across page breaks, so one TT18 member was assigned to an epicentre 22.3 km
from the family median; it was dropped uniformly under the pre-declared 10 km
geographic-consistency rule before any measurement. The remaining two families
are **TT17** and **TT18**, **6.17 km** apart at their published-event medians.

### Selected families and event-level timestamps

TT17 (4 events) and TT18 (4 usable events) were fixed before any waveform or
stress-drop value was seen: the first adjacent TT pair in the published table
with ≥4 listed events each and all magnitudes < 4.5 (the blind band).

| family | GeoNet ID | UTC origin | M | lat | lon | depth (km) |
|---|---|---|---:|---:|---:|---:|
| TT17 | 3307988 | 2010-05-16T17:27:22 | 2.1 | −38.195 | 178.336 | 10.0 |
| TT17 | 2015p082267 | 2015-01-31T10:32:16 | 1.5 | −38.166 | 178.340 | 14.3 |
| TT17 | 2017p683469 | 2017-09-10T21:12:24 | 1.6 | −38.153 | 178.259 | 10.9 |
| TT17 | 2018p603011 | 2018-08-12T02:44:44 | 1.5 | −38.169 | 178.284 | 12.3 |
| TT18 | 3320369 | 2010-06-09T04:42:12 | 2.4 | −38.192 | 178.375 | 5.0 |
| TT18 | 2012p261267 | 2012-04-06T16:03:15 | 2.2 | −38.193 | 178.366 | 10.5 |
| TT18 | 2013p341393 | 2013-05-07T07:34:24 | 2.2 | −38.186 | 178.371 | 8.6 |
| TT18 | 2014p966635 | 2014-12-24T15:43:24 | 2.0 | −38.195 | 178.395 | 11.9 |

Dropped: `2015p594162` (TT18, M2.4, epicentre 22.26 km from the family median —
a layout-induced family/row mismatch, not a repeater).

**Cadence.** The published catalogue has 347 events in 61 families over 17 years:
**20.4 events/yr across all families, 0.335/family/yr** (mean recurrence ≈3 yr;
published range <1–7 yr). The target has **3.85 M5+ mainshocks/yr**, so a 7-day
case window covers **7.38 %** of time and contains **25.6** family events across
the whole catalogue in expectation.

## 3. Waveform access

Three permanent stations bracket the pair with 100 Hz vertical channels:

| station | channel | distance to family centroid | epoch used |
|---|---|---:|---|
| PUZ | HHZ | 13.6 km | 2003-08-20 → 2021-11-01 |
| TWGZ | EHZ | 30.6 km | 2009-12-09 → 2026-07-21 |
| CNGZ | EHZ | 35.4 km | 2007-08-04 → 2023-10-05 |

A 120 s window (`origin−30 s` to `origin+90 s`) was fetched for every usable
event × station: **24 traces**, 200–300 kB total. Every request is receipted with
URL, status, bytes, SHA-256 and UTC in `…/raw/waveforms/receipts.json`; event
metadata receipts are in `…/raw/event_meta/receipts.json`; station metadata is
`…/raw/stations_raukumara.txt` (21,885 bytes). Cached reruns issue zero requests.

## 4. Measurement recipe (frozen)

- **Source model.** Two events in one family at one station share source-to-
  station path, site and instrument. Their velocity-spectrum ratio reduces to a
  Brune ratio
  `R(f) = A · (1+(f/fc_ref)²) / (1+(f/(r·fc_ref))²)`,
  where `A` is the moment ratio and `r = fc/fc_ref` the corner-frequency ratio.
  With `Δσ ∝ M0·fc³`, the relative stress-drop proxy is
  `log10(Δσ/Δσ_ref) = log10 A + 3 log10 r`.
- **Windows.** S window `[tS−0.5, tS+3.0] s`, `tS = hypocentral distance / 3.5 km/s`;
  noise `[tS−8, tS−4] s`. Band 2–30 Hz for spectra; 2–20 Hz for SNR and CC.
- **Fit.** Robust least squares in log space, `fc_ref ∈ [1.5,45] Hz`,
  `r ∈ [0.25,4]`, `A ∈ [0.05,20]`; fit accepted only if `R² ≥ 0.80` and
  `SE(log10 r) ≤ 0.30 dex`.
- **Reference.** The earliest event in each family (TT17 `3307988`, TT18
  `3320369`), fixed before measurement.

## 5. Results

### 5.1 Family identity (waveform CC at PUZ, S window)

| family | event | CC | lag (s) |
|---|---|---:|---:|
| TT17 | 2015p082267 | 0.323 | 1.65 |
| TT17 | 2017p683469 | 0.314 | 1.53 |
| TT17 | 2018p603011 | 0.311 | 1.63 |
| TT18 | 2012p261267 | **0.843** | 0.50 |
| TT18 | 2013p341393 | **0.902** | 0.24 |
| TT18 | 2014p966635 | **0.790** | 0.72 |

Median within-family CC **0.557**; median cross-family CC **0.309**. TT18 is
confirmed as a repeater family on the vertical component. TT17's M1.5–1.6 events
are **not** confirmed by this instrument: their CC is at the cross-family noise
level even at the ±2 s lag that contains the geometric offset. The first run's
1 s lag cap clipped a 1.26 s alignment (CC 0.21); widening to 2 s is recorded as
amendment A1 and changes no gate threshold.

### 5.2 Signal and source fits

- SNR ≥ 5 at PUZ: **4/4 TT17, 4/4 TT18**. At TWGZ: 2/3 TT17, 3/4 TT18; at CNGZ:
  0/3 TT17, 4/4 TT18.
- **No fit reaches the predeclared `R² ≥ 0.80`**: 0/18. TT17 at PUZ gives a
  coherent corner-frequency ratio (`r = 3.27, 3.73, 3.19`; `R² = 0.75, 0.74, 0.74`;
  `SE = 0.27, 0.47, 0.26 dex`), i.e. it is close to the gate but fails it. TT18
  does not: `r = 0.34, 0.34, 0.38`, `SE = 4.6–9.3 dex`, `R² = 0.37–0.54`.
- **Station agreement.** 18 event pairs measured at ≥2 stations give a median
  `|Δlog10 r| = 0.302 dex` (range 0.021–1.069). The primary–secondary (PUZ–TWGZ)
  pair for TT17 2015 is **0.49 dex**, above the 0.35 dex gate; CNGZ adds the
  largest disagreements. Agreement is therefore not demonstrated even though the
  pooled median sits just inside the threshold.
- **Repeatability.** For TT17 at PUZ only, the three stress-drop proxies are
  1.004, 1.461 and 1.200 (MAD **0.196 dex**, inside the 0.30 gate). This is one
  family at one station with unaccepted fits, not a two-family result.
- **Window-placement diagnostic.** The envelope maximum at PUZ occurs at
  7.5–8.9 s for TT17 and 5.7–10.5 s for TT18, while the frozen predicted S window
  ends at 8.2–8.7 s; the maximum falls outside the window for 3 of 6 PUZ events.
  This is a plausible cause of the missing spectral curvature and is a specific
  v2 requirement, not a licence to move the window after seeing the data.

## 6. Gates

| gate | criterion | result | verdict |
|---|---|---|---|
| G1 | within-family median CC ≥ 0.80 at PUZ, cross lower | 0.557 vs 0.309 | **fail** (TT17 not confirmed) |
| G2 | ≥3 events/family SNR ≥ 5 | 4/4 and 4/4 at PUZ | pass |
| G3 | ≥3 events/family with R² ≥ 0.80 and SE ≤ 0.30 dex | 0/18 accepted | **fail** |
| G4 | median two-station `|Δlog10 r|` ≤ 0.35 dex | not evaluable on accepted fits; raw median 0.302, worst 0.49 (PUZ–TWGZ) | **fail** |
| G5 | within-family MAD of log10 proxy ≤ 0.30 dex | 0.196 for TT17/PUZ only; no accepted two-family set | **fail** |
| G6 | both families ≥3 measured events over ≥2 years | no accepted two-family set (TT17 has none) | **fail** |
| G7 | ≥30 expected double-family case windows and ≥0.80 power at RR 2.0 | **0.081** expected windows | **fail** |

Power arithmetic (frozen): `30 close pairs × 17 yr × 3.85 M5+/yr ×
(0.335 family-events/yr × 7/365)² = 0.081` expected windows in which two close
families both have an event in the same pre-mainshock 7-day window. The required
30 is missed by a factor of **371**. With <1 case, power at RR 2.0 is **0.0**.

## 7. Verdict and what is actually blocked

**STOP before outcome association.** The blocker is not "no effect"; it is that
the two-family source measurement does not pass its own repeatability gate:

1. **One of the two families is measurable; the other is not.** TT18 (M2.0–2.4)
   is confirmed by CC 0.79–0.90; TT17's M1.5–1.6 events are at noise level on the
   vertical component at 14–19 km. A divergence between two families cannot be
   measured when one family has no confirmed repeats.
2. **Even the measurable family does not deliver an accepted source fit.**
   TT17's corner-frequency ratios are coherent across three epochs, but `R²`
   stalls at 0.74–0.75 against a 0.80 gate; TT18's ratios are unconstrained.
   Two-station agreement fails on the one pair that can be checked.
3. **Even if the measurement passed, the forecast association is underpowered by
   ~370×.** 347 catalogue events in 61 families cannot populate two close
   families in the same pre-event 7-day window often enough to test a 7-day
   precursor. This is the same information budget that made phase 0 a NO-GO.

No outcome join, AUC, Brier score, hit count or retrospective was computed. The
2010–2018 waveforms are reused archive, not a holdout; any future association is
a locked retrospective at best.

### What a v2 would need (not done here)

- A family pair with **both** members at M ≥ 2.2, so the vertical-component S
  phase is measurable at 14–20 km, or three-component/horizontal S and ocean-
  bottom data for the smaller events.
- An **S window placed on the observed envelope onset**, validated on a disjoint
  family pair before any outcome is opened; the present frozen window misses the
  maximum for half the PUZ events.
- A fit-quality statistic that is defined for near-flat ratios. `R²` is
  non-informative when two repeats have nearly the same corner frequency; the
  v2 gate should use residual scatter and the corner-ratio confidence interval,
  with a synthetic recovery test, and must be frozen before measurement.
- A larger event budget: the published 2021 catalogue (347 events) or a matched-
  filter expansion of it, with enough close-family event pairs in pre-event
  windows. The 2018 thesis table (174 parsed IDs, 160 events) is too sparse.

## 8. Files and provenance

Created (all new; no existing artifact edited):

- `scripts/research/hikurangi7_repeater_stress_divergence_v1.py` — audit, family
  selection, cached/receipted fetch, spectral-ratio measurement, gates, power
- `tests/test_hikurangi7_repeater_stress_divergence_v1.py` — 10 hermetic tests
- `data/eval/research/hikurangi7_repeater_stress_divergence_v1/protocol.json` +
  `.sha256` — frozen protocol
- `…/protocol_amendments.json` — A1 CC lag correction, prior run kept
- `…/logs/tests_red.log`, `…/logs/tests_green.log`
- `…/runs/20261203T095744Z/results.json` — every table and gate value
- `…/runs/20261203T095744Z/execution.log`, `manifest.json`, `checksums.json`
- `…/raw/literature_receipts.json`, `…/raw/event_meta/receipts.json`,
  `…/raw/waveforms/receipts.json`
- `…/raw/hughes_thesis_2021.pdf` (14,378,973 B, `2e843936…f4d`),
  `…/raw/hughes_ggg_2021.pdf` (4,111,536 B, `f3bb8ded…52f5`)

Reproduce (network cached after the first run):

```
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_repeater_stress_divergence_v1.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_repeater_stress_divergence_v1.py --emit-protocol
.venv/Scripts/python.exe scripts/research/hikurangi7_repeater_stress_divergence_v1.py --run
```

## 9. Limitations

- The family table is from the 2018 thesis chapter (160 events), not the 2021
  paper's 347-event matched-filter catalogue; the paper's SI is Cloudflare-403.
  Family membership is published and outcome-independent, but one TT18 row was a
  layout-induced mismatch and was dropped.
- Magnitudes in the thesis table and FDSN differ; FDSN magnitudes (1.5–2.4) were
  used. Absolute corner frequencies are not recovered; only within-family ratios
  are claimed, and only the ratio is used for the stress-drop proxy.
- Vertical component only. S on the vertical can be nodal; this is a stated
  instrument limitation, not a property of the families.
- `R²` is a poor gate for near-flat ratios; it is retained as frozen and its
  failure is reported, not relaxed. This is a design limitation of v1.
- No outcome was opened, so this says nothing about whether the hypothesis is
  true or false. It says the intended measurement cannot be made repeatably with
  this family pair, catalogue and station set.
