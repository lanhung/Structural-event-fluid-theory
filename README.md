# SEFT — Structural Event Fluid Theory (reference implementation)

Code accompanying the paper *"Structural event fluid theory: a measurable
framework for instantaneous wave–vortex diagnostics and event-level
prediction"*.

SEFT is a phase-preserving, structure-resolved diagnostic layer that sits on
top of Navier–Stokes / RANS / LES analysis. It represents a flow as a
catalogue of **structural carriers (SCs)** — localized objects with nine
measurable attributes (position, scale, wavevector, frequency, carrier
phase, effective mass/momentum, activity, coherence quality) — extracted
from the complex windowed space–time spectrum, classified by their distance
to the linear dispersion manifold versus the advection ridge in the
(k, ω) plane, and tracked through four canonical events (transport, fusion,
fission, decoherence).

## What this repository reproduces

| Figure | Content | Runtime |
|---|---|---|
| fig1 | Averaging blindness: fibre degeneracy of the Reynolds map | < 5 s |
| fig2 | Manifold classification + Doppler self-calibration (known truth) | < 5 s |
| fig3 | Sparse-array & noise stress test (sampling theorem in action) | ~40 s |
| fig4 | Phase-preserving reconstruction vs POD / DMD / Fourier | ~20 s |
| fig5 | Graceful degradation under nonlinearity, mixed class, ROC/AUROC | ~60 s |
| fig6 | Kelvin–Helmholtz DNS: growth rate vs Michalke, pairing-event timing vs spectral-crossover & windowed-DMD baselines | ~100 s |
| fig7 | Vortex-merger event prediction, three parameter sets | ~90 s |

All numbers quoted in the paper are written to `paper/results_paper.json`.

## Quick start

```bash
pip install -r requirements.txt
python experiments/run_all.py all        # everything (~5 min, 1 CPU core)
python experiments/run_all.py fig2 fig4  # selected figures
```

Figures appear in `paper/figs/`.

## Package layout

```
seft/spectral.py   pseudospectral 2-D Navier-Stokes solver (vorticity form,
                   rfft2, 2/3 dealiasing, RK4); (k, omega) spectra; peaks
seft/classify.py   Doppler self-calibration from the advection ridge;
                   manifold-distance wave/vortex/mixed classification
seft/mp.py         Gabor matching pursuit (SC extraction & phase-preserving
                   reconstruction); POD / DMD / Fourier baselines
seft/metrics.py    evaluation protocol estimators (AUROC, F1, ROC,
                   reconstruction fidelity, event-interval skill)
experiments/run_all.py   one script per paper figure
```

## Key conventions

* A plane wave `cos(k x − ω t)` produces a spectral peak at positive
  `(k, ω)`.
* The carrier phase of every SC is read from `arg Z` of the complex
  windowed coefficient — never from the power spectrum, which destroys it.
* Wave-type SCs live on the dispersion manifold `ω̃ = ±Ω(k)`; vortical SCs
  on the advection ridge `ω̃ ≈ 0`; peaks failing the confidence test
  (`δ_min > 3` or comparable distances to both manifolds) are flagged
  `mixed` rather than force-labelled.

## License

MIT. If you use this code, please cite the paper.

---

## Paper 2 — the real-data catalogue

The second paper applies the pipeline to **pinned public observations**
(every file SHA-256-verified by `data/fetch_data.py`): a 132-day hourly
moored ADCP record (upper 37–421 m), a deep Gulf-of-Mexico CTD cast,
NCEP reanalysis air temperature, ERA-Interim winds, and 52 years of
ERSSTv5 SST.

```bash
python data/fetch_data.py          # download + verify + parse ADCP binary
python experiments/paper2_run.py all   # ~3 min, figures -> paper2/figs/
```

| Figure | Content |
|---|---|
| p1 | the 132-day record; 91% subinertial (vortical-ridge) energy |
| p2 | line catalogue on the astronomical manifold: M2/S2/M4 at 0.03–0.06% |
| p3 | joint (k_z, ω) spectrum; vertical-propagation quadrants |
| p4 | time-resolved M2 carrier catalogue (13 SCs, γ̄=0.96) |
| p5 | **headline**: in-band ε = 0.471 (time-resolved SCs) vs 0.851 (harmonic constants) — the incoherent internal tide, budgeted |
| p6 | M5 cross-method Jaccard (honestly 0.26, with diagnosis) |
| p7 | same code on NCEP (Û=14.3 m/s, inside ERA winter bracket) and ERSST (−0.20 m/s slow SST mode → mixed) |
| p8 | M6: interface SC vs max-N² thermocline (34.5±2.6 vs 27.5 dbar) |

All numbers land in `paper2/results_paper2.json`. The ADCP parser
(`dolfyn` 1.3.0) predates NumPy 2; `fetch_data.py` installs documented
shims so the stack runs on current scientific Python.
