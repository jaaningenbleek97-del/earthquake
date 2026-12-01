# GRACE Follow-On shadow test v1 — locked rule

Research only; no public warning and no change to live cards, models, ledgers or schedules.
The first issue is the UTC time the standalone program actually records a result, not the
observation month. No backfill. Use fixed PB2002 sites, nearest 5-degree grid cell, 1200 km
Az2 and 6/12-month same-sign tails from `gravity_ocean_control.py`. This is a Panet-inspired
alarm rule, not a published earthquake forecast. CSR/GFZ GSM and GAD exact matched native
windows, then GSM and GSM+GAD. All four maps must have an extreme of the same sign.
The baseline maps and Gaussian bounds are frozen from the previously executed ocean-control
run, with calibration input closed by 2022-01-01. Recreate its per-centre nuisance fit from
those exact training bytes and prove reference thresholds match. Snapshot the 12 calendar
month prefix (at most one missing), input hashes and download receipts; require the newest
available matched month to have ended within 105 days. Never treat missing as a quiet call.

Alarm: nonzero four-way score at the station grid point. Mask a site, without treating it as
negative, if a known shallow M7.5+ occurred within 750 km in the preceding 180 days. Target:
M7.5+ shallow (<=70 km) v2 declustered mainshock assigned to the nearest eligible Bird station
within 500 km, after the actual issue and through 90 days. Forecast case assignment uses the
frozen stations; if closest is masked, record lack of coverage rather than reassign. The
comparison is against the smoothed catalog-only frequency up to 2026-01-01, ranked at the same
number of alerts over common covered station-issues. Report distinct hits, false-alert windows,
coverage and outcome timing separately. No claimed probability for the binary gravity alarm.

Run at most one research issue per UTC calendar month, using an actual receipt for each native
input. Keep prior snapshots immutable. Score after the window ends, not before; use later catalog
vintages for labels, and report enrollment dates and independent events. A first issue without an
outcome is not a skill result. No automatic recurrence is installed by the first-run command.
