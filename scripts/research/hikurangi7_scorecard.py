"""Hikurangi-7 intake: deterministic candidate scorecard (no data scoring).

Ranks eight mainshock-precursor experiment candidates for the Hikurangi M5+
7-day box against a fixed rubric.  Every count in `evidence` is copied from an
audited artifact (registry file, feature matrix, probe_summary.json) and is
listed with its source path in the audit doc.  This script only multiplies and
sorts numbers that were fixed before it ran.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_intake"

WEIGHTS = {
    "novelty": 1.0,       # not in 102 strategies / 30 IDEAS / 4 AI-era / carbon nulls
    "mechanism": 1.0,     # physical proximity + causal plausibility at the interface
    "exactness": 1.0,     # per-event timestamped measurement, not a monthly average
    "archive": 1.5,       # public, replayable, as-of clock < 7 d, release vintages
    "power": 2.0,         # usable measurements and label count per 7-day window
    "nuisance": 1.0,      # matched nulls / confound control
    "cost": 0.5,          # inverse implementation cost
}

CANDIDATES = [
    {
        "id": "Qc-D",
        "name": "Coda-Q attenuation time-lapse, forearc stations",
        "claim": "7-day change in coda Q^-1 (4-20 Hz) at Hikurangi forearc stations precedes v2 first/mainshock M5+",
        "scores": dict(novelty=4, mechanism=4, exactness=5, archive=5, power=4, nuisance=3, cost=4),
        "overlap_ids": ["idea_bpositive (rank 40, b-value)", "geonet.dvv (dv/v)", "no coda/attenuation entry in IDEAS or strategy_rank"],
        "brainstorm_overlap": "round-1 Grok #2 Coda-Shape Encoder (ambient-noise coda *shape*, never executed); Qc-D is earthquake-coda attenuation, a different observable",
        "endpoints": ["https://service.geonet.org.nz/fdsnws/event/1/", "https://service.geonet.org.nz/fdsnws/station/1/", "https://service.geonet.org.nz/fdsnws/dataselect/1/"],
        "sample": "7,524 M>=3.0 box events 2016-2026 (13.2/wk); 99 event-station pairs <=100 km/wk upper bound; 55 active 3-C stations; 41 v2 7-day hits / 568 windows",
        "clock": "archive 200 at >=2.0 d, 204 at <=1.75 d; NRT 200 through 8 d but bytes shrink after ~4 d",
        "verdict": "feasible; 7-day MDE ~6-10% of Qc, adequate for published 20-50% changes",
    },
    {
        "id": "SWS-D",
        "name": "Shear-wave splitting delay time-lapse (stress-forecast)",
        "claim": "7-day change in mean SWS delay time at forearc stations precedes Hikurangi M5+",
        "scores": dict(novelty=4, mechanism=5, exactness=5, archive=5, power=2, nuisance=2, cost=2),
        "overlap_ids": ["sws.db source", "hobitss.deep source", "sws_obs_tlag / sws_land_tlag (single constant after 2019-09-12)", "swsdb_nz_n / swsdb_nz_dt (8 / 7 unique values)", "no SWS entry in IDEAS or strategy_rank"],
        "brainstorm_overlap": "round-1 Gemini SeisCohere-FM names polarization anisotropy as a feature, not an SWS delay forecast; no protocol exists",
        "endpoints": ["https://service.geonet.org.nz/fdsnws/dataselect/1/", "https://mfast-package.geo.vuw.ac.nz/", "https://splitting.gm.univ-montp2.fr/DB/public/splittingDB.txt"],
        "sample": "same event/station base; MFAST A/B acceptance assumed 30-50% -> ~30-50 measurements/wk",
        "clock": "same archive edge; measurement window ends T-2",
        "verdict": "measurement feasible, 7-day power marginal: 2-sigma MDE ~25-30% of a 0.2 s mean delay",
    },
    {
        "id": "SF-P",
        "name": "Offshore absolute-pressure gauge residual (hikurangi.press)",
        "claim": "seafloor pressure transients precede shallow Hikurangi M5+",
        "scores": dict(novelty=4, mechanism=5, exactness=4, archive=2, power=1, nuisance=3, cost=2),
        "overlap_ids": ["hikurangi.press (7 raw files)", "pore_apg_hpa / pore_rbr_dbar (0 non-null)", "stable_slowslip (rank 5)", "slowslip_high (rank 62)"],
        "endpoints": ["data/raw/hikurangi.press/APG_hikurangi_2019.json", "data/raw/hikurangi.press/Data-20220730T223122Z-001.zip"],
        "sample": "2019 APG + 2019-2021 RBR campaign only; 0 rows in the 22,983-day feature matrix",
        "clock": "published 2022-01-11 / 2022-07-31, after the measurements; no live 2026 release",
        "verdict": "blocked: no as-of 7-day series and overlapping slow-slip track",
    },
    {
        "id": "PP-B",
        "name": "IODP U1518/U1519 borehole pore pressure",
        "claim": "formation pore-pressure transients precede Hikurangi M5+",
        "scores": dict(novelty=4, mechanism=5, exactness=4, archive=1, power=1, nuisance=3, cost=2),
        "overlap_ids": ["iodp.pore source", "pore_u1518_kpa / pore_u1519_kpa (0 non-null)", "earthscope.strain", "slow-slip family"],
        "endpoints": ["data/raw/iodp.pore/"],
        "sample": "3 raw files; 0 rows in the feature matrix",
        "clock": "2018-2019 observatory deployment; no live release",
        "verdict": "blocked: no live as-of series; pore pressure is in the excluded strain/pore class",
    },
    {
        "id": "TP-H",
        "name": "T-phase / hydroacoustic offshore detection",
        "claim": "offshore foreshock/microseismicity visible hydroacoustically before M5+",
        "scores": dict(novelty=4, mechanism=4, exactness=4, archive=1, power=2, nuisance=2, cost=1),
        "overlap_ids": ["no connector", "no hydrophone in registry"],
        "endpoints": ["none public in NZ"],
        "sample": "no NZ hydrophone archive; IMS Cape Leeuwin is ~5,000 km away",
        "clock": "no replayable local archive",
        "verdict": "blocked on data access",
    },
    {
        "id": "TIR-N",
        "name": "Night-time thermal-IR residual (already ingested)",
        "claim": "skin-temperature anomaly precedes M5+",
        "scores": dict(novelty=1, mechanism=1, exactness=3, archive=5, power=2, nuisance=1, cost=5),
        "overlap_ids": ["nasa.tir source", "tir_ts / tir_* (17 columns)"],
        "endpoints": ["https://power.larc.nasa.gov/api/temporal/daily/point"],
        "sample": "daily 1981-2026 point series at four boxes",
        "clock": "3-day latency, replayable",
        "verdict": "not new; already ingested and weather-confounded",
    },
    {
        "id": "IS-E",
        "name": "ETVZ infrasound / microbarom band",
        "claim": "microbarom amplitude change precedes M5+",
        "scores": dict(novelty=4, mechanism=1, exactness=4, archive=3, power=1, nuisance=1, cost=3),
        "overlap_ids": ["geonet.infrasound source", "infra_is05..is36 / infra_etvz_band (0 non-null)", "bgr.infrasound"],
        "endpoints": ["https://service.geonet.org.nz/fdsnws/dataselect/1/query?network=NZ&station=ETVZ"],
        "sample": "1 station, 250 km from the box centre; 0 rows in the feature matrix",
        "clock": "2014-2025 barometer, 2025+ infrasound channel",
        "verdict": "registered but empty; off-box and weather-dominated",
    },
    {
        "id": "MT-E",
        "name": "Magnetotelluric / seismo-electric field",
        "claim": "crustal conductivity or self-potential transient precedes M5+",
        "scores": dict(novelty=4, mechanism=3, exactness=4, archive=1, power=1, nuisance=1, cost=1),
        "overlap_ids": ["intermagnet.gin (remote)", "ulf_pc5_nt / ulf_dbdt_nt (ingested)", "no MT connector"],
        "endpoints": ["none continuous in the box"],
        "sample": "no continuous public MT/SP array in the Hikurangi box",
        "clock": "no archive",
        "verdict": "blocked on data access",
    },
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in CANDIDATES:
        total = sum(c["scores"][k] * WEIGHTS[k] for k in WEIGHTS)
        rows.append({**c, "weighted_total": round(total, 2),
                     "normalised_0_100": round(100 * total / (5 * sum(WEIGHTS.values())), 1)})
    rows.sort(key=lambda r: -r["weighted_total"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    payload = {"rubric_weights": WEIGHTS, "max_total": 5 * sum(WEIGHTS.values()), "candidates": rows}
    (OUT / "candidate_scorecard.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (OUT / "candidate_scorecard.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "id", "name", "weighted_total", "normalised_0_100", "verdict"]
                   + [f"score_{k}" for k in WEIGHTS])
        for r in rows:
            w.writerow([r["rank"], r["id"], r["name"], r["weighted_total"], r["normalised_0_100"], r["verdict"]]
                       + [r["scores"][k] for k in WEIGHTS])
    print(f"{'rk':>2} {'id':<6} {'total':>6} {'/100':>5}  name")
    for r in rows:
        print(f"{r['rank']:>2} {r['id']:<6} {r['weighted_total']:>6} {r['normalised_0_100']:>5}  {r['name']}")


if __name__ == "__main__":
    main()
