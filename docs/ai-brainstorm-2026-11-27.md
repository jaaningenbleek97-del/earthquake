# AI-era idea brainstorm — five frontier models (2026-11-27)

Five independent frontier models were asked the same question after the lab's
four AI-era methods (signal factory, world-model surprise, superforecaster,
causal-DAG refutation) all came back null/negative. All five converged on the
same five directions.

## Prompt used

> Brainstorm 5 new ideas for an experimental earthquake-prediction lab. It
> forecasts first/mainshocks (global M7+, NZ M5+ boxes) on 30-day windows, scored
> against a dumb catalog-clustering baseline. It already tested dozens of
> unconventional drivers (solar wind, geomagnetic, sunspot, tides, ionosphere,
> GNSS, slow-slip, ambient-noise dv/v) and 4 AI-era methods (LLM signal factory,
> self-supervised world-model surprise, LLM superforecaster, causal-DAG
> refutation engine) — all null or negative; a refutation engine showed the
> signals were autocorrelation, sign-flips, and aftershock artifacts. The lab has
> Google Colab GPU/CPU and wants to lean hard into modern AI. Give 5 NEW ideas,
> each crazier than the last, targeting NEW information (raw waveforms,
> remote-sensing imagery, physics simulation, literature mining, hypothesis
> search) rather than re-combining exhausted drivers. For each: name, one-line
> description, why different from what failed, and the Colab GPU angle. Be
> concrete and earthquake-specific, not generic AI hype.

*(The agy runs got a "Answer directly, do NOT read files or use tools" prefix;
the Codex run was allowed to use tools and it read the repo's own research
records first. All runs used the same core prompt above.)*

---

## 1. Grok 4.7

1. **Protocol Archaeologist** — LLM reads precursor papers and emits only
   executable, timestamped recipes; the harness replays them on the frozen
   ledger. It never outputs a probability, so memorized quake dates cannot move
   the score. Recipes that collapse to exhausted drivers are rejected before
   running. Colab: GPU embedding index (SPECTER2) to filter duplicates.
2. **Coda-Shape Encoder** — masked autoencoder on ambient-noise cross-correlation
   spectrograms; tests whether coda *shape* shifts before NZ M5+. Colab: T4/L4
   fine-tunes a small spectrogram MAE.
3. **Interferogram Patch Model** — Sentinel-1 interferogram + VIIRS thermal
   patches as images; asks whether spatial *pattern* (not scalar mean) carries
   signal. Orbital ramp / tropospheric / cloud are pre-registered negative
   controls. Colab: fine-tune Prithvi-EO / ConvNeXt on T4.
4. **Rate-and-State Adjoint** — rate-and-state spring-sliders fit only to slip
   history known at T, rolled forward 30 days; probability = fraction of
   realizations that nucleate. No external driver, so it cannot lock onto the
   solar cycle. Colab: JAX `vmap` on T4/A100 + normalizing-flow SBI.
5. **Adjoint Hypothesis Search** — run the fault model backward: which measurable
   (available at T) would have to move for this patch to be within 30 days of
   nucleation? An LLM may only name an instrument that measures that quantity;
   the refutation battery kills candidates first. Colab: adjoint rollouts across
   thousands of perturbed faults.

Key meta-points: "the model never outputs a probability, so memorized quake
dates cannot move the score"; M7+ is underpowered — use NZ M5+ as the testbed.

## 2. Claude Opus 5.5

1. **Deep Catalog** — PhaseNet/EQTransformer + GaMMA/PyOcto over raw GeoNet and
   EarthScope waveforms to build a 5–10× larger small-event catalog; track
   sub-completeness b-value drift, repeating-earthquake slip, tremor bursts,
   foreshock "quiescence then acceleration." Colab: batched 100 Hz picking on T4.
2. **Strain-Vision** — masked autoencoder / video transformer on Sentinel-1
   interferograms (COMET LiCSAR); learns to strip atmospheric/topographic phase
   and flags spatially coherent strain-rate transients. Colab: U-Net/ViT on
   interferogram stacks.
3. **Precursor Graveyard** — open-weights LLM reads ~50k papers, extracts every
   claimed precursor (variable, region, lead, threshold, claimed skill) into an
   executable spec; each is tested on data *after* the paper's publication date
   (free preregistration). Colab: vLLM 70B quantized on A100.
4. **Fault Twin** — RSQSim/JAX rate-and-state spring-block synthetic seismicity;
   train a neural emulator + normalizing-flow posterior (SBI) mapping observables
   to the *hidden stress state*, rolled forward 30 days. Colab: GPU-vectorized
   quasi-dynamic simulator.
5. **Red Queen** — AlphaEvolve/FunSearch loop where a code LLM mutates full
   forecasting programs AND a co-evolving LLM population mutates *refutations*
   (shuffles, declustering, sign-stability, aftershock masking, spatial
   permutations). Fitness = beats baseline AND survives current best attacks.
   Colab: JAX-compiled programs scored in parallel on GPU.

Key meta-point: "adds information from the fault itself, below the magnitude of
completeness, which the clustering baseline never sees."

## 3. Gemini 4 Argon

1. **SeisCohere-FM** — stream raw 3-component continuous waveforms through a
   frozen seismic foundation model (SeisLM/PhaseNet) to measure cross-station
   wavefield rank collapse, polarization anisotropy, and non-volcanic tremor,
   after masking cataloged events and codas. Colab: stream 20 Hz from IRIS/GeoNet
   S3, int8-quantized backbone, cache embeddings <1.5 GB.
2. **InterferoCurl-ViT** — 2D wrapped SAR phase curl/divergence + nighttime
   thermal-IR residuals, sliced along fault traces vs 15 km off-fault buffers
   (same pass = control). Bypasses phase-unwrapping; kills temporal/seasonal
   autocorrelation by construction. Colab: Prithvi-EO/DINOv2 LoRA on L4.
3. **FaultMemory-VLM** — quantized VLM digitizes "dark data" (coupling maps,
   paleoseismic trench logs, radon/geochemistry tables, field bulletins) into a
   time-gated fault knowledge graph; dual (observation, publication) date locks.
   Colab: Qwen2.5-VL-7B-AWQ via vLLM + PyG graph attention.
4. **JaxQuake-RSF** — differentiable 3D boundary-element fault simulator with
   Dieterich-Ruina rate-and-state + Darcy pore-pressure; adjoint 4D-Var infers
   hidden frictional state θ(x,t), rolls forward 30 days. Colab: 5000×5000 Okada
   Green's matrix (100 MB) + 1024 parallel trajectories on L4/A100.
5. **Counterfactual-Kepler** — turns the refutation engine into a *live adversarial
   discriminator inside a GPU evolutionary loop*; evolves 4D tensor operators
   (persistent homology, stress contractions, fractional PDEs) with minimax
   fitness: skill on real data minus max skill on 100 synthetic ETAS twins,
   Fourier surrogates, and time-reversed catalogs. Colab: [101, Time, Box, Ch]
   float16 tensor, 256 programs × 101 worlds in ~1.5 s.

Key meta-point: "stress cannot sign-flip" — hard conservation laws make the
physics approach orthogonal to naive clustering.

## 4. GPT-OSS 120B

1. **SN-VArray** — self-supervised 3D-CNN on continuous raw ambient noise to
   learn a latent "virtual array" of wavefield coherence. Colab: mixed-precision
   3D-CNN, Dask-GPU, tensors in GCS.
2. **AGWI** — diffusion model reconstructs 3D atmospheric gravity-wave fields
   from limb-sounder radiance; transformer predicts seismicity. Colab: fine-tune
   a pretrained diffusion model.
3. **PIGES** — differentiable finite-element stress model + conditional diffusion
   generator sampling rupture nucleation patterns from GPS/InSAR strain. Colab:
   JAX FEM + mixed-precision diffusion.
4. **Lit-KG** — multimodal knowledge graph (text+figures+tables) from the whole
   open-access seismology literature, mined by a vision-language model + GNN
   reasoning to surface unseen mechanisms. Colab: CLIP-style encoder + LLaMA + PyG.
5. **Evo-Prompt** — LLM iteratively generates/tests/evolves natural-language
   hypotheses via Monte-Carlo tree search scored by downstream validation
   improvement. Colab: LLM inference via vLLM, tree search across notebooks.

## 5. GPT-6.2 Sol (ChatGPT Plus, via Codex CLI — the "real" best GPT)

This run was allowed to use tools; it read the repo's `research.md`,
`architecture.md`, and `models.md` first and checked overlap against the 99
ranked strategies before answering.

1. **The Missing Microquake Catalog** — reprocess continuous GeoNet waveforms in
   two NZ boxes; test whether newly detected microquakes migrate along a fault
   toward a common patch before an M5+. Colab: pretrained phase picker +
   GPU template matching; replay with GeoNet's 7-day archive lag.
2. **Fault-Crossing Radar** — spatial model on pre-issue Sentinel-1 tiles
   detecting a narrow deformation gradient growing/migrating across a mapped
   fault trace; shifted fault traces as a negative control. Colab: compact U-Net
   on phase+coherence with injected deformation.
3. **Can the Fault State Be Recovered?** — simulate thousands of frictional fault
   histories, hide the stress field, train a model to distinguish a growing
   rupture from a stalled swarm; use *pairs of near-identical observable
   histories with different outcomes* to bound identifiability. Colab: JAX
   rate-and-state + small ensemble on thinned histories.
4. **Turn Old Seismology Figures into Detectors** — VLM mines paper figures +
   methods for measurable signatures (e.g. repeating events jumping between
   fault strands in a preferred order); produces sourced, frozen recipes. Colab:
   quantized VLM over figure-caption pairs.
5. **Evolve Detectors Against a World Where They Should Fail** — evolutionary
   program search over waveform-derived locations/families/timing; must beat
   synthetic archives designed to fool it (clustering, autocorrelation, station
   outages, sensitivity drift); "run the entire search on each synthetic archive
   so the best real-data program competes against the best pattern found by
   chance."

Key meta-points: shifted-fault-trace control; identifiability-limit pairs;
"for boxes without usable coverage, issue the baseline probability; an NZ result
earns a global test."

---

## Convergence (five models, one answer)

| Theme | Grok | Claude | Argon | GPT-OSS | GPT-6.2-sol |
|---|---|---|---|---|---|
| Raw waveforms / deep catalog | ✅ | ✅ | ✅ | ✅ | ✅ |
| InSAR as images | ✅ | ✅ | ✅ | ✅ | ✅ |
| Physics simulation / digital twin | ✅ | ✅ | ✅ | ✅ | ✅ |
| Literature mining | ✅ | ✅ | ✅ | ✅ | ✅ |
| Evolutionary/adversarial search | ✅ | ✅ | ✅ | ✅ | ✅ |

**Consensus order of attack** (cheapest → craziest):

1. Deep/microquake catalog (waveform reprocessing — cheapest, uses existing data)
2. InSAR-as-images (remote sensing)
3. Physics twin (rate-and-state digital twin)
4. Literature mining (auto-test every published precursor)
5. Evolutionary/adversarial search (the refuter *inside* the loop — the endgame)

The single most-repeated insight across all five: the fix is **new information**
(waveforms, pixels, physics, the literature) plus making the refutation engine an
**adversary inside the search**, not a filter applied after it.
