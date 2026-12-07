"""Plain-English data-source inventory for the "How it works" page.

Everything here is assembled programmatically from the canonical registries so
the page cannot drift from the code:

  * ``ingest.run.WAVE1_SOURCES`` .. ``WAVE4_SOURCES``  — the connector registry
  * ``ingest.watchdog.SPECS``                          — freshness/coverage specs
  * ``eval.hunt.driver_family`` / ``hunt_family``       — the feature grouping
  * ``eval.score`` / ``eval.hunt`` / ``eval.skill``     — the scoring functions

The only hand-written data is the short plain-English ``SOURCE_META`` and
``GROUP_META`` labels below. They are pinned by tests to cover every registered
source ID and every feature family *exactly*, so a missing entry fails CI rather
than silently dropping a source from the page.

Important distinctions this inventory preserves (and the page must explain):

  * **A source (connector) is not a signal (feature column).** One connector can
    feed many columns, and many columns are lags / differences / rolling
    summaries / model outputs, not independent sensor readings.
  * **A group (feature family) is not a sensor type.** The ``wave2`` family is a
    legacy software catch-all, not one physical measurement; the ``solar`` group
    also holds magnetic-storm responses measured at Earth; ``combo`` columns are
    computed interactions between two other inputs.
  * **Sources are not individually "scored" in any issued sense.** The selection
    scan (``run_hunt``) scores *feature columns* against a Spearman rank
    correlation, not against a calibrated probability, and does not write the
    issued chance. Issued cards carry experimental probability estimates;
    Brier / log information gain and reliability checks assess their performance.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from eqpred.ingest.run import (
    WAVE1_SOURCES,
    WAVE2_SOURCES,
    WAVE3_SOURCES,
    WAVE4_SOURCES,
)
from eqpred.ingest.watchdog import SPECS, REQUIRED, coverage_report
from eqpred.paths import feature_dir

# provider = who publishes it, in plain English; what = what it actually measures.
SOURCE_META: dict[str, dict[str, str]] = {
    # --- wave 1 (solar / space weather / global catalog) ---
    "usgs.comcat": {
        "provider": "U.S. Geological Survey (USGS)",
        "what": "Global earthquake catalog (ComCat). The scoreboard, the target list, and the aftershock model all read this. Required to issue a card.",
    },
    "usgs.comcat.versions": {
        "provider": "U.S. Geological Survey (USGS)",
        "what": "Version history of catalog magnitudes (ComCat 'event detail'), so a later magnitude change is not treated as information we had at issue time.",
    },
    "nasa.omni": {
        "provider": "NASA OMNI (space-physics archive)",
        "what": "Solar wind speed, density, and the interplanetary magnetic field, plus Kp / Dst / F10.7 geomagnetic indices. Required to issue a card.",
    },
    "nasa.omni_storm": {
        "provider": "NASA OMNI",
        "what": "Hourly geomagnetic-storm onsets (Dst), used to locate magnetic-cusp alignment.",
    },
    "wilcox.spf": {
        "provider": "Wilcox Solar Observatory (Stanford)",
        "what": "The Sun's polar magnetic field strength, the input to the rare huge-quake (M8+) alert window. The archive has ended.",
    },
    "sidc.silso": {
        "provider": "SILSO (Royal Observatory of Belgium)",
        "what": "Daily sunspot number, north and south hemisphere split.",
    },
    "computed.geometry": {
        "provider": "Computed locally (no external feed)",
        "what": "Tides, lunar and planetary geometry, and calendar controls, calculated from orbital mechanics rather than measured.",
    },
    "noaa.swpc": {
        "provider": "NOAA Space Weather Prediction Center",
        "what": "Short operational JSON: live Kp and GOES X-ray flare state (OMNI also carries Kp, so this is an overlay).",
    },
    "noaa.psl": {
        "provider": "NOAA Physical Sciences Laboratory",
        "what": "Long-period climate indices (e.g. PDO, AMO) as a slow background.",
    },
    "oulu.neutron": {
        "provider": "University of Oulu / DOMC neutron monitors",
        "what": "Ground-level cosmic-ray neutron counts (uncorrected station values are kept in the scan as a deliberate control).",
    },
    "oulu.gle": {
        "provider": "University of Oulu",
        "what": "Ground-level enhancement (GLE) onset flags — days when a solar particle storm is detected at ground level.",
    },
    "iers.eop": {
        "provider": "International Earth Rotation Service (IERS)",
        "what": "Earth's rotation: length of day and polar motion.",
    },
    "lasp.lisird": {
        "provider": "LASP (University of Colorado)",
        "what": "Total solar irradiance, Mg II index, and Lyman-alpha — the Sun's energy output.",
    },
    "cneos.fireball": {
        "provider": "NASA CNEOS",
        "what": "Fireball / meteor events, treated as a dust-related control.",
    },
    "cdaw.cme": {
        "provider": "NASA CDAW",
        "what": "Coronal mass ejection (CME) catalog — eruptions leaving the Sun.",
    },
    "bom.mjo": {
        "provider": "Bureau of Meteorology (Australia)",
        "what": "Madden–Julian Oscillation phase, a slow tropical weather pattern.",
    },
    "gfz.hpo": {
        "provider": "GFZ Potsdam",
        "what": "Hp30, a mid-latitude magnetosphere index.",
    },
    "nasa.donki": {
        "provider": "NASA DONKI",
        "what": "Solar flares, high-speed streams, and solar energetic particles (SEP).",
    },
    # --- wave 2 (NZ / regional sensors) ---
    "geonet.fdsn": {
        "provider": "GeoNet (New Zealand)",
        "what": "New Zealand earthquake catalog (magnitude 3 and up), a denser local overlay on the global catalog.",
    },
    "geonet.gnss": {
        "provider": "GeoNet",
        "what": "New Zealand GPS ground positions (Tilde), a local measure of ground motion.",
    },
    "ngl.gnss": {
        "provider": "Nevada Geodetic Laboratory (NGL)",
        "what": "GPS positions for New Zealand, Japan, and Chile sites.",
    },
    "ngl.midas": {
        "provider": "Nevada Geodetic Laboratory (NGL)",
        "what": "MIDAS long-term station velocities, a slow background for GPS stations.",
    },
    "igs.tec": {
        "provider": "International GNSS Service (IGS) / JPL",
        "what": "Ionosphere total electron content (TEC) maps, a measure of the ionized upper atmosphere.",
    },
    "copernicus.era5": {
        "provider": "Copernicus / ECMWF",
        "what": "ERA5 weather reanalysis over New Zealand — surface pressure and soil wetness as a loading signal.",
    },
    "intermagnet.gin": {
        "provider": "INTERMAGNET",
        "what": "Ground magnetic-field measurements at NZ, Pacific, Japan, and Chile stations.",
    },
    "uhslc.tide": {
        "provider": "University of Hawaii Sea Level Center",
        "what": "Daily sea-level heights.",
    },
    "comet.insar": {
        "provider": "COMET (LiCSAR)",
        "what": "Satellite radar (InSAR) ground-motion time series. No lightweight public series is on the store, so it is empty.",
    },
    # --- wave 3 (Japan / Chile, particle radiation, water mass, slow slip) ---
    "fdsn.japan": {
        "provider": "USGS FDSN (Japan)",
        "what": "Japan earthquake catalog slice (practice box).",
    },
    "fdsn.chile": {
        "provider": "USGS FDSN (Chile)",
        "what": "Chile earthquake catalog slice (practice box).",
    },
    "noaa.goes_protons": {
        "provider": "NOAA GOES satellites",
        "what": "Integral proton flux / solar energetic particles.",
    },
    "noaa.goes_electrons": {
        "provider": "NOAA GOES satellites",
        "what": "Integral electron flux in the magnetosphere.",
    },
    "csr.grace": {
        "provider": "University of Texas (CSR) GRACE-FO",
        "what": "Satellite water-mass (mascon) estimates, a monthly loading signal.",
    },
    "cams.so2": {
        "provider": "Copernicus Atmosphere Monitoring Service",
        "what": "Sulfur-dioxide column over Kermadec, a volcanic gas proxy.",
    },
    "slowslip.sse": {
        "provider": "Slow Earthquake Database",
        "what": "Slow-slip events on the Hikurangi margin.",
    },
    "esa.swarm": {
        "provider": "European Space Agency (Swarm)",
        "what": "Satellite magnetic-field residual.",
    },
    "esa.cses": {
        "provider": "China Seismo-Electromagnetic Satellite (CSES)",
        "what": "High-energy particle detector (HEPD). Currently missing from the store.",
    },
    "radon.public": {
        "provider": "IRON soil-radon network (Italy)",
        "what": "Soil radon gas. The archive ends in 2021.",
    },
    "earthscope.strain": {
        "provider": "EarthScope / UNAVCO",
        "what": "Borehole strainmeters. The public archive ends in 2023.",
    },
    # --- wave 4 (ocean, volcano, tremor, groundwater, radio, foils) ---
    "noaa.dart": {
        "provider": "NOAA / GeoNet DART",
        "what": "Ocean-bottom pressure (tsunami gauges).",
    },
    "si.gvp": {
        "provider": "Smithsonian Global Volcanism Program",
        "what": "Holocene volcanic-eruption record.",
    },
    "eqdb.tremor": {
        "provider": "Slow Earthquake Database",
        "what": "New Zealand tectonic tremor and low-frequency earthquakes.",
    },
    "hydro.wells": {
        "provider": "NZ Hilltop / USGS NWIS",
        "what": "Groundwater well levels.",
    },
    "ucar.cosmic2": {
        "provider": "UCAR COSMIC-2",
        "what": "GPS radio-occultation scintillation (S4), a measure of ionospheric roughness.",
    },
    "gi.haarp": {
        "provider": "HAARP (University of Alaska)",
        "what": "HAARP transmitter campaign on/off, kept as a control for radio experiments.",
    },
    "geonet.dvv": {
        "provider": "GeoNet",
        "what": "Ambient-noise seismic velocity change (dv/v), a crustal stress proxy.",
    },
    "ham.wspr": {
        "provider": "WSPR amateur-radio network",
        "what": "High-frequency radio path signal-to-noise over New Zealand.",
    },
    "wiki.pageviews": {
        "provider": "Wikimedia",
        "what": "Wikipedia earthquake-page view counts — a social attention foil, not a physical signal.",
    },
    "hydro.surface": {
        "provider": "NZ regional councils / POWER",
        "what": "Lake and river stage plus soil wetness.",
    },
    "mgds.gnssa": {
        "provider": "MGDS (Hikurangi GNSS-A)",
        "what": "Seafloor acoustic-GPS positions on the Hikurangi margin.",
    },
    "geonet.roti": {
        "provider": "GeoNet RINEX",
        "what": "Rate-of-TEC-change and GPS cycle slips, another ionospheric measure.",
    },
    "nasa.smap": {
        "provider": "NASA SMAP",
        "what": "New Zealand soil moisture from satellite.",
    },
    "superdarn.unwin": {
        "provider": "SuperDARN (Unwin, Invercargill)",
        "what": "High-frequency radar backscatter, a measure of the ionosphere.",
    },
    "vlf.public": {
        "provider": "Public VLF transmitters",
        "what": "Very-low-frequency radio (NWC or a northern transmitter), a foil. Currently missing from the store.",
    },
    "nasa.tir": {
        "provider": "NASA",
        "what": "Thermal infrared / surface-skin temperature, a foil.",
    },
    "das.haast": {
        "provider": "Haast / Southern Cross partnership",
        "what": "Distributed acoustic sensing along a cable. A partnership stub — no data is pulled yet.",
    },
    "gcmt.cmt": {
        "provider": "Global CMT Project",
        "what": "Earthquake fault mechanisms (moment tensors), describing how the ground slipped.",
    },
    "eqdb.nied": {
        "provider": "NIED (Japan)",
        "what": "Japan tectonic tremor.",
    },
    "hobitss.sws": {
        "provider": "HOBITSS (NZ ocean-bottom seismometers)",
        "what": "Shear-wave splitting measurements from offshore instruments.",
    },
    "hobitss.obs": {
        "provider": "HOBITSS",
        "what": "Offshore earthquake catalog from ocean-bottom seismometers.",
    },
    "geonet.cmt": {
        "provider": "GeoNet",
        "what": "New Zealand moment-tensor (fault mechanism) solutions.",
    },
    "hikurangi.sse2019": {
        "provider": "2019 Hikurangi slow-slip project",
        "what": "The 2019 Hikurangi slow-slip earthquake catalog and waveforms.",
    },
    "geonet.rupture": {
        "provider": "GeoNet",
        "what": "Finite-fault rupture models of past New Zealand earthquakes.",
    },
    "sws.db": {
        "provider": "Shear-wave splitting database",
        "what": "Shear-wave splitting measurements across New Zealand.",
    },
}

# Feature-family labels. These are the groups the selection scan reports; each
# is a set of *columns*, not a sensor, and several are computed rather than
# measured (combo, graph, cusp, coulomb, migration, quiet).
GROUP_META: dict[str, str] = {
    "wave2": "Local and regional sensors — GPS ground motion, ground magnetic fields, ionosphere (TEC), water, strain, and other measurements. A broad legacy software bucket, not one physical signal.",
    "solar": "Solar activity, solar wind, and magnetic storms, including storm responses measured at Earth (Kp, Dst, GOES particles).",
    "climate": "Weather, climate, and slow atmospheric patterns (ERA5, MJO, ocean indices).",
    "slowslip": "Slow fault movement, tectonic tremor, and low-frequency earthquakes.",
    "geometry": "Moon, Sun, and planet geometry, tides, and calendar controls.",
    "earth": "Earth rotation and pole movement (length of day, polar motion).",
    "cosmic": "Cosmic rays and neutron-monitor measurements.",
    "mass": "Water-mass and gravity measurements (GRACE).",
    "volcano": "Volcanic activity and volcanic gases (SO2, eruption record).",
    "catalog": "Earthquake catalog and sequence statistics (may include aftershocks).",
    "fresh_catalog": "Statistics of earthquakes classified as first or independent shocks (aftershocks stripped).",
    "combo": "Calculated interactions between two other signals (x_… columns).",
    "graph": "Earthquake network and graph calculations.",
    "mechanism": "Fault-motion and earthquake-mechanism (moment-tensor) measurements.",
    "dust": "Fireballs, meteors, and dust-related calculations.",
    "spf": "Solar polar magnetic fields (the Wilcox SPF window).",
    "infrasound": "Very-low-frequency sound measurements.",
    "quiet": "Calculated quiet-background and residual signals.",
    "migration": "Movement of earthquake clusters along and across a fault.",
    "cusp": "Calculated magnetic-cusp alignment.",
    "pressure": "Ground and seafloor pressure measurements.",
    "slab": "Earthquakes within the descending tectonic plate.",
    "mantle": "Shear-wave splitting and deeper-Earth measurements.",
    "coulomb": "Calculated fault-stress (Coulomb) proxies.",
    "interface": "Earthquakes near the boundary between tectonic plates.",
    "offshore": "Offshore ocean-bottom sensor measurements.",
    "radio": "Radio / radar measurements (SuperDARN).",
    "schumann": "Schumann-resonance measurement.",
    "rupture": "Earthquake rupture (finite-fault) information.",
    # Non-driver families — excluded from the numeric scan but named for completeness.
    "foil": "Deliberate controls (Wikipedia views, VLF, thermal IR, calendar days) that are not physical earthquake signals.",
    "sequence": "Sequence-object and foreshock statistics used only by the short-horizon sequence scan.",
    "analog": "Analogue (historical pattern) matching.",
    "other": "Any column not matched by a named family.",
}

WAVES = {
    "wave1": WAVE1_SOURCES,
    "wave2": WAVE2_SOURCES,
    "wave3": WAVE3_SOURCES,
    "wave4": WAVE4_SOURCES,
}

WAVE_LABELS = {
    "wave1": "Solar, space weather, and the global catalog",
    "wave2": "New Zealand and regional sensors",
    "wave3": "Japan / Chile, particle radiation, water mass, slow slip",
    "wave4": "Ocean, volcano, tremor, groundwater, radio, and controls",
}


def _wave_of(source: str) -> str:
    for wave, members in WAVES.items():
        if source in members:
            return wave
    return "unlisted"


def _off_spec_status(source: str, root: Path | None = None) -> dict[str, Any]:
    """Basic presence info for a registered source that has no freshness spec.

    These are static archives (catalog slices, moment tensors, rupture models)
    that ``watchdog.SPECS`` does not clock, so ``coverage_report`` skips them.
    Report whether data is on disk, without pretending to grade freshness.
    """
    from eqpred.ingest.run import try_latest_raw
    from eqpred.stamp import parse_utc

    out: dict[str, Any] = {
        "status": None,
        "verdict": None,
        "note": "Static archive (no freshness clock).",
        "n_rows": 0,
        "n_days": 0,
        "first_observed_at": None,
        "last_observed_at": None,
        "coverage_pct": None,
        "max_gap_days": None,
    }
    try:
        frame = try_latest_raw(source, root)
    except Exception:
        frame = None
    if frame is not None and not frame.empty:
        out["n_rows"] = int(len(frame))
        out["verdict"] = "complete"
        out["status"] = "untracked"
        if "observed_at" in frame.columns:
            days = parse_utc(frame["observed_at"]).dt.floor("D").dropna().drop_duplicates().sort_values()
            out["n_days"] = int(len(days))
            if len(days):
                out["first_observed_at"] = str(days.min())
                out["last_observed_at"] = str(days.max())
    else:
        out["verdict"] = "missing"
        out["status"] = "missing"
    return out


def _sources_inventory(root: Path | None = None) -> dict[str, Any]:
    """Registered sources, grouped by ingest wave, with live status and coverage."""
    cov = coverage_report(root=root)
    by_source = {row["source"]: row for row in cov.get("sources", [])}

    wave_rows: dict[str, list[dict[str, Any]]] = {}
    for wave, members in WAVES.items():
        rows = []
        for sid in members:
            meta = SOURCE_META.get(sid, {})
            cov_row = by_source.get(sid) or _off_spec_status(sid, root)
            rows.append(
                {
                    "source": sid,
                    "provider": meta.get("provider", ""),
                    "what": meta.get("what", ""),
                    "role": cov_row.get("role", ""),
                    "required": bool(cov_row.get("required", False)),
                    "status": cov_row.get("status"),
                    "verdict": cov_row.get("verdict"),
                    "note": cov_row.get("note"),
                    "n_rows": cov_row.get("n_rows", 0),
                    "n_days": cov_row.get("n_days", 0),
                    "first_observed_at": cov_row.get("first_observed_at"),
                    "last_observed_at": cov_row.get("last_observed_at"),
                    "coverage_pct": cov_row.get("coverage_pct"),
                    "max_gap_days": cov_row.get("max_gap_days"),
                    "has_freshness_spec": sid in by_source,
                }
            )
        wave_rows[wave] = rows

    required = list(REQUIRED)
    return {
        "waves": {
            wave: {"label": WAVE_LABELS[wave], "sources": wave_rows[wave]}
            for wave in WAVES
        },
        "required": required,
        "as_of": cov.get("as_of"),
        "missing": cov.get("missing", []),
        "stale": cov.get("stale", []),
        "publisher_lag": cov.get("publisher_lag", []),
    }


def _groups_inventory(root: Path | None = None) -> dict[str, Any]:
    """Feature families with live column counts, from the actual feature table."""
    from eqpred.eval.hunt import _driver_columns, hunt_family

    path = feature_dir(root) / "global_daily.parquet"
    if not path.exists():
        return {"groups": [], "driver_columns": 0, "total_columns": 0}
    frame = pd.read_parquet(path)
    columns = _driver_columns(frame)
    families: dict[str, list[str]] = {}
    for col in columns:
        families.setdefault(hunt_family(col), []).append(col)
    ordered = sorted(families, key=lambda g: (-len(families[g]), g))
    groups = [
        {
            "family": fam,
            "label": GROUP_META.get(fam, "Unlabelled group"),
            "n_columns": len(families[fam]),
            "examples": sorted(families[fam])[:4],
        }
        for fam in ordered
    ]
    return {
        "groups": groups,
        "driver_columns": len(columns),
        "total_columns": int(len(frame.columns)),
    }


def _scoring_explainer() -> dict[str, Any]:
    """How things are scored, in plain English, grounded in the actual code."""
    return {
        "headline": (
            "Two different kinds of number are produced here, and they are scored differently: "
            "an experimental chance estimate (the issued card) and a search for patterns across signal columns."
        ),
        "issued_card": {
            "title": "The experimental estimate (the issued card)",
            "what": (
                "Each morning the first-shock model estimates the chance of at least one first large "
                "earthquake in a region within the card's time window. Fitting a model is "
                "not evidence of reliable calibration: a number such as 40% still needs "
                "to be checked against how often those events actually happen."
            ),
            "score": [
                "Brier score — the average squared gap between the chance and what happened (0 or 1). Lower is better; reported against the usual-rate and aftershock baselines.",
                "Information gain — the mean log-score of the card minus the mean log-score of the rolling five-year rate. Positive means the card placed higher probability on what actually happened than the usual rate did; this is the ticket for leaving climatology.",
                "Hits — saved calls use causal first-shock declustering (aftershocks stripped under v1/v2); ledger tolerance grading checks in-box, in-window hits with near-miss grace bounds.",
                "Reliability — hit rate compared with the stated chance in bins, so a card that says 40% but hits 10% of the time is seen as overconfident.",
            ],
        },
        "selection_scan": {
            "title": "The selection scan (the hunt)",
            "what": (
                "The hunt asks, for every signal column at many delays, whether it is ranked "
                "alongside the target in training years. It uses Spearman rank correlation, "
                "not a calibrated probability, and it does not write the issued chance."
            ),
            "gates": [
                "Discover — pass a Benjamini–Hochberg false-discovery threshold (q < 0.10) on early training years.",
                "Confirm — the same sign and p < 0.05 on later training years.",
                "Replay — the sign still holds on years after the training cut. These later years have been explored repeatedly while building the model, so they are a re-check, not an untouched exam.",
            ],
            "baseline": (
                "A climate-residual sidecar also asks whether a signal beats the rolling "
                "five-year rate, using a block bootstrap on the late-train window."
            ),
        },
        "first_shock": {
            "title": "First shock vs aftershock (v1 / v2)",
            "what": (
                "The target is a first or independent shock. A later shock in the same box, "
                "no larger and within about 200 km and 10 days, is treated as an aftershock and "
                "does not count again. The stricter v2 labels remove longer aftershock sequences "
                "so the score reflects first-shock skill, not aftershock skill relabelled."
            ),
        },
        "missingness": {
            "title": "Missing data is not a non-event",
            "what": (
                "New cards require the global earthquake catalog and solar-wind feed to pass "
                "their freshness checks. Missing readings should remain unknown, not become "
                "quiet readings. Known exceptions in earlier research scripts are documented "
                "in the quality audit; those exploratory results need correction before stronger claims. "
                "A refused card is not an earthquake miss, and a stale card left on screen is not a fresh update."
            ),
        },
        "caution": (
            "This is experimental research, not a validated public-safety warning. A large "
            "displayed chance is not proof of a calibrated prediction; the Results tab is the "
            "only place where these numbers are checked against what actually happened."
        ),
    }


def build_sources_inventory(root: Path | None = None) -> dict[str, Any]:
    """The full plain-English inventory the How page renders."""
    sources = _sources_inventory(root)
    groups = _groups_inventory(root)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "basis": {
            "registered_connectors": len(
                [s for wave in WAVES.values() for s in wave]
            ),
            "freshness_specs": len(SPECS),
            "required_sources": len(REQUIRED),
            "feature_families": len(groups["groups"]),
            "driver_columns": groups["driver_columns"],
            "total_columns": groups["total_columns"],
        },
        "sources": sources,
        "groups": groups,
        "scoring": _scoring_explainer(),
    }
