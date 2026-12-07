# Antigravity Carbon High follow-up backlog

Source: existing Antigravity earthquake project chat, **Local Earthquake Tests Review**. Desktop screenshots of its priority list are retained in `data/eval/research/carbon_high_followup/`. Its findings are leads to reproduce, not established facts. All work is local and experimental; no historical output may be overwritten, and the daily process stays enabled.

## Scoring and provenance
- Compare grading semantics in `score.py`, `saved_calls_score`, `csep`, `battery` and `vote_freeze`, including region aliases and v1/v2. Use separate v2 research output; leave historical ledger and recipes byte-identical.
- Verify whether batch pruning rewrites unchanged files. Do not rewrite or delete any issued file; investigate atomic writes for new batches without exercising live paths. Audit the existing `insar_verify.py` change for silent mid-file JSONL corruption; leave the existing shadow protocol edit intact pending review.
- Verify no silent overlap fallback, Davidson lag/split, catalog-card magnitude floor / East-West IDs / input mutation, and prefix invariance. Fix reproduced failures in isolated research paths or with tests in a scratch mirror; no deployment.
- Prototype a versioned v2 shrinkage/calibration comparator offline, not a live track.

## Science
- GeoNet sequence coverage and migration cluster selection; matched non-overlapping 3/7-day v2 scoring (30 days only as an explicitly separate comparator if support permits).
- Two-sided causal refutation and fixed physical sign hypotheses for low F10.7 / southward Bz; short horizons and event-time detection power.
- Fixed shrinkage stack of AMR curvature, polar motion and solar phase, with purged walk-forward scoring against v2 catalog climate. Verify the exact historical candidate, feature and vintage definitions before interpreting any gain.
- Coherence-masked, planar-detrended fault-zone InSAR: prove paired coherence and fault geometry are actually available before scoring. Check continuous overlapping GeoNet station data for ambient-noise phase coherence / dv/v; five-minute snapshots are not continuous data. Preserve any quantitative feasibility blockers and do not invent results.
