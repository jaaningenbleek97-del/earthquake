# AI-era idea brainstorm — round 2 (cutting-edge, non-overlapping) — 2026-11-27

Round 1 (see `ai-brainstorm-2026-11-27.md`) converged on five themes: raw
waveforms/deep catalog, InSAR-as-images, physics twin, literature mining,
evolutionary/adversarial search. Round 2 used an improved prompt that (a) named
Google Colab Pro explicitly as a real resource, (b) listed *everything tried AND
everything round 1 suggested* as excluded, and (c) demanded genuinely cutting-edge
techniques. Result: a qualitatively different tier of answers that stop hunting
precursors and start engineering systems where a spurious result is structurally
unrepresentable or automatically vetoed.

## Improved prompt (round 2)

> You are an elite research scientist helping an experimental earthquake-prediction
> lab break through a hard plateau. **Project:** forecasts first/mainshocks (global
> M7+, Hikurangi M5+, Alpine M5+, Kermadec M6+) on 30-day windows, scored against a
> dumb catalog-clustering baseline. Discipline: frozen ledger; strict
> no-future-leakage; v2 declustered labels (first/mainshocks only); evaluated once
> on a held-out era. **Already tried and null:** 99 ranked strategies + 30 research
> families; solar-terrestrial family; four AI-era methods (signal factory,
> world-model surprise, superforecaster, causal-DAG refutation); foreshock
> hypotheses. **Prior brainstorm (treat as exhausted):** raw-waveform/deep-catalog,
> InSAR-as-images, rate-and-state twin, literature-mining, evolutionary/adversarial
> search. **Resource:** Google Colab Pro (T4/L4/A100, background execution, optional
> TPU). **Ask:** 5 NEW directions, each more radical than the last, on NONE of the
> lists above, leaning on cutting-edge AI (foundation models, diffusion/flow
> generative models, neuro-symbolic reasoning, GFlowNets/Bayesian optimization,
> test-time compute, agentic multi-model swarms, self-play/RL, world models).

---

## 1. Grok 4.7 (took 10 min, 7 tool calls — the most rigorous of the four)

Shared gate for all five: a synthetic unit test must pass before the real tape is
loaded (a planted precursor must be recovered; autocorrelation/sign-flip/aftershock
worlds must be refused).

1. **Zero-shot intensity foundation model** — pretrain a transformer on synthetic
   marked point processes; apply zero-shot to the real catalog. Three null contexts
   (no tape, phase-randomized tape, v1 labels) must be beaten by a margin that held
   sign on both pre-holdout halves. No coefficient to sign-flip; autocorrelation is
   an explicit null. (In-context intensity estimation, Berghaus et al. 2026.)
2. **Event-measure flow with a pre-registered control region** — conditional flow
   matching over the next-30-day marked point set, plus control boxes in the same
   latitude band; killed if a control moves as much as the target (a global-rate
   confound, not a box precursor).
3. **Proof-carrying cards** — a card is legal only with a machine-checked proof of
   three lemmas: zero deviation on any spectrum-preserving surrogate; sign-stable on
   every pre-holdout era split; unchanged when aftershocks are added back. A grammar
   model proposes terms; an SMT/interval checker accepts or rejects. Raw levels of a
   trending series are a *type error*, so a sunspot correlation cannot be written
   down. (Neuro-symbolic synthesis.)
4. **GFlowNet policy posterior, deployed as the mixture** — sample complete card
   policies from a DSL; reward = min(real gain − surrogate gain, sign stability,
   v1<v2 kill). Issue the posterior *mixture*, not the mode. A rare feature cannot
   be issued as near-certainty (KL cap to climatology).
5. **Veto swarm: a card is a failed proof** — specialist agents (autocorrelation,
   sign-flip, aftershock, Mc change, station outage) race to build an *executable
   null* that reproduces the apparent gain; a process reward model trained by
   self-play scores chains. The first verified veto forces climatology. (Large-
   reasoning-model test-time compute as a multi-agent swarm.)

Key line: *"If the tape is truly null, all five should issue the baseline. That is
the design."*

## 2. Claude Opus 5.5

1. **Geodetic Foundation Model (GNSS-FM)** — masked-patch transformer pretrained on
   ~20k NGL GNSS time series; hazard head on slow-slip/transient embeddings.
2. **Neural-Operator Stress Transfer** — Fourier neural operator surrogate for
   elastic/viscoelastic dislocation Green's functions → cumulative ΔCFS over the NZ
   fault model; deterministic mechanics, not a pattern detector.
3. **Seismic Prior-Fitted Network (Seismic-PFN)** — transformer pretrained on 10⁷
   synthetic catalogs (renewal, stress-release, slow-slip, ETAS, null); the real
   catalog only enters as context → Bayesian posterior predictive with zero fitting
   to the ledger.
4. **Diffusion Posterior Sampling of Plate Coupling** — score-based diffusion prior
   on coupling/slip-deficit maps, conditioned on GNSS → full posterior over the
   hidden locking state and stored moment.
5. **Satellite-Gravity Precursor Hunt with a Generative Null** — GRACE/GRACE-FO
   gravity-gradient foundation model + diffusion-generated null ensemble (the
   Panet-Tohoku mass-transport angle).

## 3. Gemini 4 Argon

1. **Cross-Tectonic Foundation Tokenization with Differentiable Spectral Whitening &
   Dual-Timestamp RoPE** — time-series foundation model (MOIRAI/Chronos) over the
   70 streams, 2D RoPE on (T−observed, available−observed), a causal latent spectral
   whitening bottleneck that zeroes power >60-day and solar/annual harmonics, and a
   residual log-odds head on the frozen baseline.
2. **Time-Reversed Doob h-Transform Schrödinger Bridges & Girsanov Path-Integral
   Scoring** — conditional flow matching learns the velocity field into the
   mainshock nucleation basin; at T, integrate the Girsanov likelihood ratio along
   the 60-day trajectory (benign storms/slow-slip are orthogonal to the bridge).
3. **Amortized GFlowNet Posterior over Differentiable Signal Temporal Logic (dSTL)
   Cascades** — GFlowNet samples temporal-logic trees ∝ exponentiated out-of-fold
   gain, Bayesian-averaged over 10k diverse programs; captures "dog that didn't
   bark" veto clauses (A Until NOT B).
4. **Test-Time Training on Cross-Frequency Phase-Locking via Complex Kuramoto Neural
   Operators** — keep only unit-modulus phases (|z|≡1, immune to amplitude/sensor
   drift); TTT adapts the fast weights at each T; readout = spectral radius of the
   adapted coupling matrix.
5. **Adversarially Blinded Multi-Agent RL Prediction Market (Hanson LMSR + Kelly
   bankruptcy)** — 12 specialist agents with non-overlapping sensory partitions trade
   in a market that *opens at the baseline price*; a dominant "cynical defender"
   shorts back to climatology; agents trading on artifacts go bankrupt via Kelly.

## 4. GPT-6.2 Sol (ChatGPT Plus, via Codex — read the repo + round-1 note first)

1. **Forecast from the catalog you actually had** — learn the observation/measurement
   process behind catalog entries; draw plausible *past* catalogs from version
   history and replay the baseline on each. Fixes threshold crossings, box
   membership, unstable counts caused by review latency. (Catalog measurement skill,
   not a precursor.)
2. **Learn a mainshock rate from fault geometry across regions** — dated geometry
   graph (sections, bends, stepovers, junctions) + graph encoder + prior-fitted
   transformer to estimate background rate from donor tectonic systems.
3. **Calibrate what the historical experiment could have detected** — an
   injection-recovery benchmark: inject finite-duration GNSS displacements at known
   amplitude/lead/duration, measure how strong a signal would have had to be to
   survive *this archive and this scoring*. A detection-power curve, not a forecast.
4. **Train on interventions in real rock, test whether anything transfers** — a
   multimodal transformer on instrumented lab rock-rupture experiments, with
   loading protocols/specimens held out; then a single frozen dimensionless
   representation tested on a predeclared Earth measurement (scale-transfer is the
   critical risk).
5. **Let AI design the offshore observation that could decide the question** —
   Bayesian experimental design + a GFlowNet to value seafloor acoustic-ranging
   geometries by their power to separate null vs forecast-relevant deformation.
   "It never searches historical earthquake scores for a winning precursor."

---

## Round-2 synthesis — the new emergent themes

Round 1 said "get new information." Round 2 said something deeper: **stop trying to
find a signal; build a system where a spurious result cannot be written down or
cannot survive.**

1. **Make the artifact unrepresentable / un-survivable** — proof-carrying cards
   (Grok), veto swarm with executable nulls (Grok), null-context gating (Grok),
   spectral whitening (Argon), generative null ensembles (Claude), control regions
   (Grok). The refutation engine evolved from a *post-hoc filter* into a *type
   system* and an *adversary inside the loop*.
2. **Generative posterior inference over hidden state** — diffusion posterior
   sampling (Claude), Schrödinger bridges + Girsanov (Argon), Prior-Fitted Networks
   (Claude, GPT), GFlowNet posteriors (Argon, Grok). Infer the unobservable state as
   a full distribution, not a point estimate.
3. **Foundation models on specific observables** — GNSS (Claude), gravity (Claude),
   point processes (Grok), multi-stream time series (Argon).
4. **Agentic / market mechanisms** — multi-agent RL prediction market (Argon),
   veto swarm (Grok). Capital-at-risk and adversarial defence as calibration.
5. **Audit the measurement/scoring process itself** — catalog measurement-error
   replay (GPT), injection-recovery detection power (GPT), AI-designed offshore
   experiment (GPT). These ask "could the null be an artifact of *what we measured*,
   not of the physics?"

The single sharpest shared insight, from Grok: *if the tape is truly null, all five
methods should correctly issue the baseline — that is the design.* Round 2's ideas
are engineered so that the honest answer (no signal → climatology) is what a
well-built system returns, rather than a hallucinated precursor.
