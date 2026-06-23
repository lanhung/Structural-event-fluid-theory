"""seft.classify — Doppler self-calibration and manifold-distance typing."""
import numpy as np


def doppler_selfcal(peaks, Umax=1.2, tol=0.12, refine_tol=0.15):
    """Estimate the background advection speed from the advection ridge.

    Scans candidate slopes of the line w = U k through the origin (RANSAC
    style), then refines by least squares over the inliers.  With multi-axis
    arrays the same procedure applied per axis yields the velocity vector
    via U_j = dw/dk_j.
    """
    best_U, best_score = 0.0, -1
    for Uc in np.linspace(0.0, Umax, 241):
        score = np.sum(np.abs(peaks[:, 1] - Uc * peaks[:, 0]) < tol)
        if score > best_score:
            best_score, best_U = score, Uc
    inl = np.abs(peaks[:, 1] - best_U * peaks[:, 0]) < refine_tol
    if inl.sum():
        best_U = float(np.sum(peaks[inl, 0] * peaks[inl, 1]) /
                       np.sum(peaks[inl, 0] ** 2))
    return best_U, int(inl.sum())


def manifold_classify(peaks, U, Omega, dw_res, delta_mix=3.0, ratio_mix=0.6):
    """Manifold-distance classification with a mixed/unresolved class.

    For each peak (k, w): intrinsic frequency wt = w - U k; distances to the
    wave manifold |wt -+ Omega(k)| and to the advection ridge |wt|, both
    normalised by the spectral resolution dw_res.  The label is the closer
    manifold unless the confidence test fails (delta_min too large, or the
    two distances are comparable), in which case the peak is flagged 'mixed'.

    Returns list of dicts with keys k, w, wt, d_wave, d_vort, delta, label.
    """
    out = []
    for k, w in peaks[:, :2]:
        wt = w - U * k
        d_wave = min(abs(wt - Omega(k)), abs(wt + Omega(k))) / dw_res
        d_vort = abs(wt) / dw_res
        dmin, dmax = min(d_wave, d_vort), max(d_wave, d_vort)
        label = 'wave' if d_wave < d_vort else 'vortex'
        if dmin > delta_mix or (dmax > 0 and dmin / dmax > ratio_mix):
            label = 'mixed'
        out.append(dict(k=k, w=w, wt=wt, d_wave=d_wave, d_vort=d_vort,
                        delta=dmin, label=label))
    return out


def match_truth(peaks, truth, wk=1.0, ww=0.3):
    """Nearest-truth matching in (k, w); truth rows are (label, k, w_lab)."""
    labels = []
    for k, w in peaks[:, :2]:
        best, bd = None, np.inf
        for typ, kt, wl in truth:
            dd = wk * abs(k - kt) + ww * abs(w - wl)
            if dd < bd:
                bd, best = dd, typ
        labels.append(best)
    return labels
