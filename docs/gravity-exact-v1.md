# Panet directional gravity: exact follow-up feasibility gate

## Result: not scored, not a negative detection result

Panet et al. 2022 ([paper](https://doi.org/10.1029/2022JB024542), local copy
`data/eval/research/gravity_stage0_v1/panet2022.pdf`) specifies a Tohoku anomaly
analysis, not a prespecified worldwide earthquake forecast. Sections 3.2 and 4
supply six- and twelve-month residual maps, Gaussian percentile gates, and
sign-consistent spatial cluster comparisons across two processing centres with
and without the ocean model restored. Section 6 says extending it to other
subduction zones entails adapting the frame orientations and investigating
scales. No universal conversion from a cluster to an earthquake alarm (region,
magnitude, deadline) is supplied. The published Tohoku analysis can be
replicated on Tohoku; generalisation to unseen events requires a predeclared
extension, not a rule that can be copied verbatim. The earlier `gravity-broad`
test used a different, geometry-fixed proxy and is not that replication.

## Executed timing gate

Matched decompressed data for all 178 native CSR/GFZ RL06.3 GSM products used
in the earlier Follow-On experiment to NASA CMR SHA-512 metadata. Compared the
same 49 monthly issue dates (Jan 2022–Jan 2026), a 105-day maximum observation
age and a seven-day cross-centre end-date matching tolerance. With a generic
60-day delay, all 49 dates have a pair. With real product creation timestamps
(an optimistic earliest-availability bound), only 12 do. With checksum-matched
CMR revision timestamps (archive evidence, not first worldwide release), only
11 do. 154/178 archived product vintages were created later than the assumed
60-day mark. Only three of the eight events in the earlier exploratory
Follow-On analysis had any score window coinciding with a CMR-backed pair.
This is only timing overlap; no alarm or directional forecast was issued or
scored. Ocean variants and a replacement for the historical GRGS solution
would further constrain a faithful operational adaptation.

An older public RL06.1 archive listing exists for each centre and is also
saved. These are distinct versions; do not substitute them for RL06.3 without
byte-specific vintage verification and a locked product processing rule. Nor
would earlier versions make this already-studied era an unseen test. An honest
forward experiment needs a defined geometry-to-alarm rule locked before new
outcomes and a dated archive of the actual input bytes as obtained. No live
shadow forecast, scheduled task or change to a frozen model/card was made.

Reproduce using `scripts/research/gravity_exact_gate.py` and `tests/test_gravity_exact_gate.py`.
Raw CMR and release listings, checksums, exact date-by-date eligibility, failed
and passing tests, and JSON summary are in `data/eval/research/gravity_exact_v1/`.
The existing worldwide result remains a retrospective comparison only.

## Follow-up: historical directional endpoint gate executed

The known-case check recomputed the §3.2-style six- and twelve-calendar-month
residuals, Gaussian reference tails (1/99% GRGS, 5/95% CSR) and same-sign
intersection on the cached 49-point directional maps. It uses the explicit
missing-month policy and even-window convention in `gravity_panet_endpoint.py`;
this is not a complete replication of the published spatial/ocean workflow.
The known positive lobe at 142°E, 44°N in February 2011 passes both windows in
both solutions: 1200 km Az2 **+0.03995 mE GRGS / +0.03795 mE CSR**, 1400 km
**+0.03482 / +0.03077 mE**. At 1200 km, 14 of 49 regional cells pass with the
same sign in both solutions. These numbers describe a known case only; neither
published-vintage availability before the quake nor forecast power is shown.

A fresh public download archived the four matched September 2026 CSR/GFZ GSM
and GAD products with local receipt UTC times and SHA-256. That is an input
capture demonstration, not an issued experimental watch, an active scheduler,
or a complete forward test. Still missing: frozen alarm rule, validated ocean
restoration and cluster stage, and new forecast outcomes. Do not report a score
or backdate a prediction. Local evidence and test logs are in
`data/eval/research/gravity_panet_endpoint_v1/`.
