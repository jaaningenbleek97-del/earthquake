# Detection-Power Oracle v2 — actual v2 mainshock event times

Status: **research-only harness audit** (injection-recovery), runs on data already on
disk, changes nothing frozen and issues no forecast. This page supersedes the
*alignment and floor numbers* of `docs/detection-power-oracle.md` /
`docs/detection-power-oracle-results.md`; those files and
`data/eval/research/detection_power.json` are preserved unchanged as the v1 record.

Run: `.venv/Scripts/python.exe scripts/research/detection_power_v2.py --emit-protocol`
then `--run` (≈3 min CPU). Protocol declared before any battery score:
`data/eval/research/detection_power_v2/protocol.json` (`declared_at`
2026-12-02T12:02:38Z, status `frozen-before-scores`).

---

## 1. What was wrong with v1

v1 aligned its injected bumps to **ends of contiguous `30_*_y == 1` runs**, not to
mainshock times. A 30-day label is 1 on every day whose *next* 30 days contain a
declustered quake, so a run end is the **last quake of a cluster** (or the day the
window closes), and earlier cluster members are never represented.

Independently rebuilding the v2 event set from `decluster_causal_v2` actual
`observed_at` timestamps (which reproduces the tape labels exactly on closed days)
gives:

| region | develop events | v1 run-ends | run-ends / events | median offset | mean offset | max offset | events >7 d off | events >30 d off |
|---|---|---|---|---|---|---|---|---|
| global | 491 | 194 | 39.5 % | +3 d | +9.9 d | +116 d | 253 (51.5 %) | 120 |
| hikurangi | 143 | 106 | 74.1 % | 0 d | +5.3 d | +71 d | 29 (20.3 %) | 7 |
| alpine | 52 | 45 | 86.5 % | 0 d | +2.1 d | +48 d | 4 (7.7 %) | 1 |
| kermadec | 136 | 103 | 75.7 % | 0 d | +3.4 d | +32 d | 28 (20.6 %) | 2 |

Offsets are `run_end − event` in days: positive means the v1 bump was injected
**after** the event it is supposed to precede. Whole-tape counts (including the
2009+ era) and the per-region max are in `offsets_vs_old.json`.

Two further defects in the v1 primary grid:

- **Support straddled the event.** With W = 7 d FWHM, σ = 2.97 d and the ±4σ
  support is 23.8 d wide. At the v1 lead L = 3 d, 8.9 d of the bump (37 % of its
  support) sat on or after the event day; at L = 7 d, 4.9 d (21 %) did. Only
  L = 14 d was pre-event-clean. The v1 headline "W = 7 floor ≈ 0.5σ" pooled
  L = 3/7/14, so part of that floor was measured with a bump that overlapped the
  event and its immediate aftermath.
- **Out-of-grid events.** The catalog now extends past the tape's last day; naive
  index arithmetic puts those events at index ≥ n (or negative). v2 drops them
  explicitly; nothing is wrapped or clipped.

## 2. Frozen protocol (summary)

- **Events:** v2 declustered mainshocks (`decluster_causal_v2`, 200 km / 10 d,
  parents = full catalog above the threshold), `observed_at` floored to the tape's
  UTC midnight grid. Same grid as `global_daily.parquet` `issue_time` (verified).
- **Injection:** Gaussian bumps with **fixed lead L = 14 d, FWHM W = 7 d**
  (σ = 2.97 d, support ±12 d), amplitude in units of the carrier's own σ.
  Support must be fully in-grid (`centre − 4σ ≥ 0`) and strictly pre-event
  (`centre + 4σ < event day`); otherwise the event is dropped, never wrapped.
- **Non-overlap:** supports must be pairwise disjoint; a greedy earliest-first
  pass keeps one bump per event. Develop-era kept bumps: global 288/491,
  hikurangi 116/143, alpine 47/52, kermadec 109/136.
- **Era:** floor on develop (≤ 2008-12-31) only; later era (≥ 2009) report-only.
- **Carriers:** seeded white noise and standardised real `tidal_strain`.
- **Battery:** `refute_edge` verbatim (detrend, sign stability, v1→v2 aftershock,
  200 phase surrogates). No threshold changed.
- **Controls:** clean carrier; matched random-time no-signal injection with the
  same count and non-overlap rule; true events shifted +365 d; v1-only events
  (those v2 declustering removes) as an aftershock gate.
- **Reading rules** R1–R7 (clean refuted, no random false positive, shifted
  refuted, finite floor, AUROC rises with amplitude, aftershock gate, later era
  report-only) were written into `protocol.json` before the sweep.

## 3. Results

Detection floor = lowest amplitude (× carrier σ) whose develop-era verdict is
`SURVIVED`, among 0.1/0.2/0.5/1/2/3/5σ.

| region | carrier | bumps | floor | recovered | clean | random | shifted | aftershock gate |
|---|---|---|---|---|---|---|---|---|
| global | white_noise | 288 | **1.0σ** | 4/7 | refuted | refuted | refuted | refuted |
| global | real_tidal_strain | 288 | **0.5σ** | 5/7 | refuted | refuted | refuted | — |
| hikurangi | white_noise | 116 | **0.5σ** | 5/7 | refuted | refuted | refuted | refuted |
| hikurangi | real_tidal_strain | 116 | **0.5σ** | 5/7 | refuted | refuted | refuted | — |
| alpine | white_noise | 47 | **0.5σ** | 5/7 | refuted | refuted | refuted | refuted |
| alpine | real_tidal_strain | 47 | **0.5σ** | 5/7 | refuted | refuted | refuted | — |
| kermadec | white_noise | 109 | **0.5σ** | 5/7 | refuted | refuted | refuted | refuted |
| kermadec | real_tidal_strain | 109 | **0.5σ** | 5/7 | refuted | refuted | refuted | — |

- **All reading rules pass:** 8/8 cells have a finite floor; clean carriers,
  random-time injections and +365 d shifted injections are refuted at every
  amplitude (zero false positives); AUROC rises monotonically from ~0.49–0.51 at
  0.1σ to 0.66–0.69 at 5σ; the structural aftershock gate finds 0 violations
  across 1,211 events (720/215/81/195 by region) and the v1-only injection is
  never credited to v2.
- **Aftershock decoy behaves correctly:** at 5σ the v1-only injection scores
  AUROC 0.51–0.54 against the v1 label but 0.49–0.50 against v2 — the decoy is
  visible only on the label it was planted in.
- **Later era is report-only and non-verdict-bearing:** `refute_edge` scores its
  verdict on the develop era, so a 2009+ injection is `refuted` by construction.
  Its AUROC is still sensible (0.55–0.69 at 1–5σ across cells), but it is not a
  second detection floor and is labelled as such in `results.json`.
- **AUROC dilution persists:** a 7-day bump marks ~7 of each 30 pre-window days.
  Even 5σ reaches only 0.66–0.69, so scoring — not physics — remains the binding
  limit for brief transients.

## 4. What this changes

- The qualitative v1 conclusion survives: **the battery has detection power for a
  pre-event transient at roughly 0.5–1σ of the carrier's variability**, with zero
  false positives, so the driver refutations are not vacuous.
- The specific v1 alignment and floor are superseded. The corrected floor is
  0.5σ in 7/8 cells and 1.0σ for global/white noise; the v1 global result rested
  on a 39.5 % subsample of develop events whose bumps could sit up to 116 d late,
  and two of its three leads had support overlapping the event.
- The correction direction is conservative for the "null is informative" claim:
  v2 injects *more* events, strictly before the quake, with no post-event
  overlap, and still recovers at 0.5–1σ. It does not rescue any driver — no real
  driver reached that amplitude in the scored archive.

## 5. Limits

- One fixed L/W primary by design (L = 14, W = 7); sensitivity to other
  leads/widths is a separate declared run, not part of this floor.
- Strict non-overlap discards 41 % of global develop events; the floor is for the
  non-overlapping subset, which is the honest single-bump design.
- The 2009+ era is too sparse for a second floor and is report-only.
- Gaussian shape only; a window/peak detector is still the honest next step if
  brief transients are considered physically plausible.

## 6. Artifacts

| path | contents |
|---|---|
| `scripts/research/detection_power_v2.py` | benchmark (protocol emit + sweep) |
| `tests/test_detection_power_v2.py` | 17 tests (pure functions + tape integration + gate) |
| `data/eval/research/detection_power_v2/protocol.json` / `protocol.md` | frozen protocol, input hashes, alignment audit |
| `data/eval/research/detection_power_v2/results.json` | every curve/verdict, reading rules, input verification |
| `data/eval/research/detection_power_v2/event_times.csv` | per-event timestamp, day index, bump centre, kept/dropped reason |
| `data/eval/research/detection_power_v2/offsets_vs_old.json` | run-end vs actual-event offset audit |
| `data/eval/research/detection_power_v2/summary.md` | compact result tables |
| `data/eval/research/detection_power_v2/tests_red.log`, `tests_green.log`, `execution.log` | TDD + execution receipts |
| `data/eval/research/detection_power_v2/results_pre_gatefix.json` | superseded run kept to show the gate fix changed no score |
| `data/eval/research/detection_power_v2/results_pre_csvfix.json` | superseded run kept to show the CSV pairing fix changed no score |

Both superseded files contain byte-identical carrier curves to `results.json`; only
the structural gate result and the per-event CSV pairing changed. A run-time
assertion now refuses to continue if a bump centre is not exactly `lead` days
before its own event.

Reproduce: `.venv/Scripts/python.exe -m pytest tests/test_detection_power_v2.py -q`
then `--emit-protocol` and `--run`. No downloads; the tapes, catalog and
`wave1_daily.parquet` are read from the checkout.
