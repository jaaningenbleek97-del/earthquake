# Raw waveform morphology — Stage 0 intake

Status: archive retrieval and independent decoding verified; prediction not tested.
Scope: research only. Leave the Alpine InSAR download and all live cards/schedules untouched.

## Distinctness audit

Read the runnable IDEAS tuple, docs/research.md, both AI brainstorm notes, and the live
strategy registry at `src/eqpred/eval/strategy_rank.json` (102 ranked entries, not the
older reported 99). The previously documented `data/eval/strategy_rank.json` location
was absent. No ranked strategy name/description contains dvv/waveform/noise/spectr;
this is a name screen, not proof that no related experiment ever ran.

Important correction: raw waveforms are NOT entirely new plumbing. Existing
`src/eqpred/ingest/dvv.py` downloads night HHZ traces at BFZ/PUZ/WVZ/JCZ, reduces them
to autocorrelations and a stretched dv/v scalar. Do not repackage dv/v as a new idea.
Candidate distinction: causal spectral shape and waveform-distribution changes,
not earthquake count/rate, new GNSS/strain, or another dv/v threshold.

## Executed feasibility check

Local directory: `data/eval/research/raw_waveform_stage0/`.
Saved GeoNet FDSN documentation and a five-minute NZ.BFZ.10.HHZ archive request
starting 2018-01-01T11:00:00 UTC. The date was chosen as a fixed technical probe,
not selected by an earthquake outcome. Both returned HTTP 200.
Raw miniSEED: 36,352 bytes. `downloads.jsonl` retains URLs, request times, lengths,
SHA-256 and status. Independent ObsPy decoding yielded one 100-Hz trace with
30,219 finite samples and no reported gaps. Actual trace extends slightly beyond
request endpoints; any downstream feature must explicitly trim to its window.
Full decode result: `decode_verification.json`.

Source: https://www.geonet.org.nz/data/access/FDSN
Archive documentation specifies waveform data seven days behind present;
near-real-time service covers only the latest eight days. Existing dv/v code uses
an assumed two-day latency: do NOT inherit it for this new archive-based study.
Historical availability of individual records remains unverified.

## Bounded next experiment, before viewing prediction scores

- Start with Hikurangi, using two existing station channels BFZ/PUZ, one fixed
  five-minute UTC window per day. A feasibility panel must first establish gaps,
  response epochs, clipping, unit consistency and day/night/weather contamination.
- Stage 0 representation: response-aware relative spectral-band energies and
  robust amplitude-distribution shape; no quake-count features or dv/v rebranding.
  Freeze exact bands and transforms in a versioned protocol before label scoring.
- Fit normalization on earlier training data only; require prefix invariance.
  Missing windows remain missing, never a quiet-day zero.
- Outcome: Hikurangi M5+ first/mainshocks, 30-day window; report v1 and v2 separately.
  Use a conservative seven-day archive delay plus window end, explicitly assumed
  until as-of provenance can be verified. Never use the just-observed window as
  if already published by the archive.
- Baselines: catalog usual rate and a station/environment-only model. Require
  held-era positive log-score/Brier improvements, aftershock separation,
  spectrum-preserving surrogate tests, and an injected-signal recovery control.
- Already inspected historical eras are exploratory, not untouched holdouts.
  An archive-only panel cannot establish prospective operational skill.
- Kill or redesign if the apparent edge is station response, season, weather,
  earthquake-coda contamination or missingness. Do not escalate automatically
  to a large neural model or bulk download.

No claim of a precursor or calibrated earthquake warning follows from this probe.
All downloads and test outputs remain local. No bulk waveform download launched.

## Completed 56-window panel

Fixed, outcome-blind plan: BFZ and PUZ; January 1–7 and July 1–7, 2018;
five-minute windows at 11:00 UTC (local night) and 00:00 UTC (local day).
The daytime observations are a diagnostic control, not an extra prediction window.
Bands fixed before extraction: 0.2–0.5, 0.5–2, 2–8 Hz. Fractions are normalized
within 0.2–8 Hz, not fractions of the entire waveform spectrum.

Implementation: `scripts/research/raw_waveform_panel.py`.
Outputs: `data/eval/research/raw_waveform_panel_v1/`.
Frozen `plan.json` predates requests. `raw/` retains 56 miniSEED recordings plus
2 response XML files. `raw/downloads.jsonl` logs source, size, SHA-256 and request
time. The script never overwrites a results-bearing run. Files are response-
corrected to velocity using ObsPy, with a 0.05/0.1/15/20 Hz prefilter and 60 dB
water level. Records are trimmed before preprocessing to prevent out-of-window
samples affecting the calculation. Gaps/overlaps, <99% coverage, nonfinite values,
missing/ambiguous/crossed response epochs and >1% repeated extrema are rejected.
The extrema heuristic is not a comprehensive clipping detector.

Executed results:
- 56/56 windows accepted; zero duplicate station/windows.
- 58/58 saved raw/metadata files independently SHA-256 verified.
- Total retained panel raw/metadata size: 2,182,198 bytes.
- Median 0.2–0.5 Hz fraction: 0.9369144925 of 0.2–8 Hz power.
- Median 2–8 Hz fraction day/night ratios: BFZ summer 1.4240, winter 2.6667;
  PUZ summer 15.0622, winter 101.2015. These are ratios of group-median
  fractions, NOT ratios of absolute high-band energy or quake probabilities.
- These short samples reveal day/night and seasonal variation; they do not
  establish its physical cause. Ocean/meteorological and local cultural-noise
  explanations are hypotheses requiring explicit controls.
- 10 targeted tests passed (new panel plus existing dv/v).
- Full repository suite: **553 passed in 445.83 s**.
  Full output: `data/eval/research/raw_waveform_stage0/full_suite_1.log`.
  Unit-test failures-before-implementation and synthetic fixtures are retained
  under `raw_waveform_stage0/` too.

No earthquake labels were loaded or scores computed. Fourteen distinct dates
are far too few to assess first/mainshock skill. The archive/response pipeline
is feasible; naive amplitude or spectral anomaly interpretation is not justified.
A larger explicitly frozen chronological protocol must include day/night,
weather, instrument epoch and earthquake-coda controls before a predictive claim.
Historical metadata are retrieved now, not proven as-of historical metadata.

Reproduce in a NEW output directory (the existing run is deliberately protected):

```
.venv/Scripts/python.exe scripts/research/raw_waveform_panel.py --out data/eval/research/raw_waveform_panel_reproduction
.venv/Scripts/python.exe -m pytest tests/test_raw_waveform_panel.py tests/test_dvv.py -q
```

Independent cache verification recipe (the executed report is
`raw_waveform_panel_v1/independent_audit.json`): load each saved row in
`raw/downloads.jsonl`, read its `local` file and compare `hashlib.sha256(bytes).hexdigest()`
to `sha256`; count 58 entries. Compare plan length to features.csv row count,
and check duplicates on station/window_start. Group features by station/season/period
and divide median day `fraction_2_8` by median night `fraction_2_8` for the diagnostic.
