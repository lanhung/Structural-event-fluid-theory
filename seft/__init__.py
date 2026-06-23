"""SEFT — Structural Event Fluid Theory reference implementation.

Modules
-------
spectral : pseudospectral 2-D solver, (k, omega) spectra, peak detection
classify : Doppler self-calibration, manifold-distance wave/vortex typing
mp       : Gabor matching pursuit (SC extraction, phase-preserving recon)
metrics  : evaluation protocol estimators (M1-M7)
"""
from . import spectral, classify, mp, metrics
__version__ = "1.0.0"
