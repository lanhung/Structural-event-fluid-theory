"""seft.ocean — ocean-observation estimators for the SEFT catalogue.

Conventions
-----------
Complex horizontal velocity w = u + i v.  With numpy's FFT (e^{-i 2 pi f t}),
a counter-clockwise rotating current w = e^{+i omega t} produces a peak at
POSITIVE f; clockwise at NEGATIVE f.  Frequencies are in cycles per day (cpd)
throughout.  For the vertical, a signal cos(kz z - omega t) with kz > 0 has
UPWARD phase propagation, which for linear internal waves corresponds to
DOWNWARD energy propagation (Leaman & Sanford 1975).
"""
import gzip
import re
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


# ----------------------------------------------------------------------
# Astronomical tidal frequencies (cpd)
# ----------------------------------------------------------------------
TIDES = {'Q1': 0.8932, 'O1': 0.9295, 'P1': 0.9973, 'K1': 1.0027,
         'N2': 1.8960, 'M2': 1.9323, 'S2': 2.0000, 'K2': 2.0055,
         'MK3': 2.9350, 'M4': 3.8645, 'M6': 5.7968}


# ----------------------------------------------------------------------
# ADCP loading and QC
# ----------------------------------------------------------------------
def load_adcp(path, sidelobe=0.93):
    """Load the QC'd mooring netCDF written by data/fetch_data.py.

    Returns U, V (nz, nt) with gaps linearly interpolated in time, bin
    depths (m, surface-positive), time (datetime64), instrument depth H,
    and the gap fraction that was filled.
    """
    import xarray as xr
    d = xr.open_dataset(path)
    H = float(np.nanmedian(d.pressure.values)) if 'pressure' in d else 442.0
    r = d.range.values
    keep = r <= sidelobe * H            # upward-looking side-lobe cut
    u = d.vel.sel(dir='E').values[keep]
    v = d.vel.sel(dir='N').values[keep]
    depth = H - r[keep]
    gap = float((~np.isfinite(u)).mean())

    def fill(x):
        n = np.arange(len(x)); m = np.isfinite(x)
        return np.interp(n, n[m], x[m])
    U = np.array([fill(row) for row in u])
    V = np.array([fill(row) for row in v])
    return U, V, depth, d.time.values, H, gap


# ----------------------------------------------------------------------
# Spectral estimators
# ----------------------------------------------------------------------
def rotary_spectrum(w, dt_days, demean=True):
    """Depth-mean rotary spectrum of complex velocity w (nz, nt).

    Returns f (cpd, >0), P_ccw, P_cw (variance-preserving normalisation is
    immaterial for line/ratio work; a Hann taper is applied).
    """
    nz, nt = w.shape
    x = w - w.mean(axis=1, keepdims=True) if demean else w
    win = np.hanning(nt)
    W = np.fft.fft(x * win, axis=1)
    f = np.fft.fftfreq(nt, d=dt_days)
    P = (np.abs(W) ** 2).mean(axis=0)
    pos = f > 0
    return f[pos], P[pos], P[f < 0][::-1]


def sine_multitaper(x, dt_days, K=8):
    """Sine-taper multitaper PSD (Riedel & Sidorenko); x is 1-D."""
    n = len(x)
    t = np.arange(1, n + 1)
    P = 0.0
    for k in range(1, K + 1):
        taper = np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * k * t / (n + 1))
        P = P + np.abs(np.fft.fft((x - x.mean()) * taper)) ** 2
    f = np.fft.fftfreq(n, d=dt_days)
    pos = f > 0
    return f[pos], (P / K)[pos], (P / K)[f < 0][::-1]


def morlet_cwt(x, dt_days, freqs_cpd, w0=6.0):
    """Complex Morlet CWT of 1-D series at the requested frequencies.

    Returns complex array (nf, nt).  Scales follow the standard relation
    f = w0 / (2 pi s) for the omega0-Morlet.
    """
    n = len(x)
    Xf = np.fft.fft(x - np.mean(x))
    omega = 2 * np.pi * np.fft.fftfreq(n, d=dt_days)
    out = np.empty((len(freqs_cpd), n), complex)
    for i, fc in enumerate(freqs_cpd):
        s = w0 / (2 * np.pi * fc)
        psi = (np.pi ** -0.25) * np.exp(-0.5 * (s * omega - w0) ** 2) * (omega > 0)
        out[i] = np.fft.ifft(Xf * np.conj(psi) * np.sqrt(2 * np.pi * s / dt_days))
    return out


def band_demod(w, dt_days, f0_cpd, half_bw_cpd):
    """Complex demodulation of (nz, nt) complex velocity about +f0 (CCW)
    and -f0 (CW) via an exact zero-phase spectral Gaussian low-pass
    (half-power half-width = half_bw_cpd).  Numerically stable at the very
    narrow relative bandwidths typical of tidal lines.

    Returns A_ccw, A_cw with
    w_band(t) ~ A_ccw e^{+i 2 pi f0 t} + A_cw e^{-i 2 pi f0 t}.
    """
    nt = w.shape[1]
    t = np.arange(nt) * dt_days
    f = np.fft.fftfreq(nt, d=dt_days)
    G = np.exp(-np.log(2) * (f / half_bw_cpd) ** 2)

    def lp(x):
        return np.fft.ifft(np.fft.fft(x, axis=1) * G[None, :], axis=1)

    A_ccw = lp(w * np.exp(-2j * np.pi * f0_cpd * t))
    A_cw = lp(w * np.exp(+2j * np.pi * f0_cpd * t))
    return A_ccw, A_cw


def kz_omega_spectrum(w, depth, dt_days):
    """2-D (kz, omega) power spectrum of complex velocity w(z, t).

    Depth bins must be uniform.  Returns kz (cpm), f (cpd) and P with the
    convention that a component e^{i(kz z - omega t)} (upward phase for
    kz>0, omega>0) maps to quadrant (kz>0, f>0).
    """
    nz, nt = w.shape
    dz = float(np.abs(np.median(np.diff(depth))))
    x = w - w.mean(axis=1, keepdims=True)
    x = x * np.hanning(nz)[:, None] * np.hanning(nt)[None, :]
    # depth axis: physical z increases upward; our 'depth' decreases with
    # index?  Sort ascending in z (= -depth) first.
    order = np.argsort(-depth)
    x = x[order]
    F = np.fft.fft2(x)
    kz = 2 * np.pi * np.fft.fftfreq(nz, d=dz) / (2 * np.pi)   # cycles per m
    f = -np.fft.fftfreq(nt, d=dt_days)
    return np.fft.fftshift(kz), np.fft.fftshift(f), np.fft.fftshift(np.abs(F) ** 2)


def phase_slope(phase, z):
    """Robust vertical wavenumber from unwrapped phase(z): kz (rad/m)."""
    ph = np.unwrap(phase)
    A = np.vstack([z, np.ones_like(z)]).T
    kz, _ = np.linalg.lstsq(A, ph, rcond=None)[0]
    return float(kz)


# ----------------------------------------------------------------------
# Line detection and matching
# ----------------------------------------------------------------------
def detect_lines(f, P, n=12, prominence=0.9, distance=8):
    pk, _ = find_peaks(np.log(P), distance=distance, prominence=prominence)
    order = pk[np.argsort(P[pk])[::-1]][:n]
    return np.sort(order)


def match_lines(f_obs, lines=TIDES, tol_pct=2.5):
    """Match observed line frequencies to astronomical lines."""
    out = []
    for fo in f_obs:
        name, ft = min(lines.items(), key=lambda kv: abs(kv[1] - fo))
        err = 100 * abs(ft - fo) / ft
        out.append((name if err < tol_pct else None, fo, ft, err))
    return out


# ----------------------------------------------------------------------
# SC blob extraction from a demodulated band
# ----------------------------------------------------------------------
def band_scs(A, depth, time_days, thresh_factor=1.5, min_pixels=24):
    """Extract SC blobs from |A|(z,t) of a demodulated band.

    Each connected region above thresh_factor x median(|A|) becomes one SC
    with attributes: tbar, zbar (energy-weighted), sigma_t, sigma_z,
    activity (sum |A|^2), kz (phase slope across depth at tbar), phase
    theta at the centroid, coherence gamma = |<e^{i phi}>| over the blob,
    and an up/down energy flag from sign(kz).
    """
    from scipy import ndimage
    mag = np.abs(A)
    mask = mag > thresh_factor * np.median(mag)
    lab, nblob = ndimage.label(mask)
    scs = []
    for b in range(1, nblob + 1):
        sel = lab == b
        if sel.sum() < min_pixels:
            continue
        wgt = mag[sel] ** 2
        zz, tt = np.where(sel)
        tbar = float(np.sum(wgt * time_days[tt]) / wgt.sum())
        zbar = float(np.sum(wgt * depth[zz]) / wgt.sum())
        st = float(np.sqrt(np.sum(wgt * (time_days[tt] - tbar) ** 2) / wgt.sum()))
        sz = float(np.sqrt(np.sum(wgt * (depth[zz] - zbar) ** 2) / wgt.sum()))
        it = int(np.argmin(np.abs(time_days - tbar)))
        col = sel[:, it]
        if col.sum() >= 4:
            kz = phase_slope(np.angle(A[col, it]), -depth[col])  # z up
        else:
            kz = np.nan
        ph = np.angle(A[sel])
        gamma = float(np.abs(np.mean(np.exp(1j * ph))))
        theta = float(np.angle(A[int(np.round(np.average(zz, weights=wgt))),
                                 int(np.round(np.average(tt, weights=wgt)))]))
        scs.append(dict(tbar=tbar, zbar=zbar, sigma_t=st, sigma_z=sz,
                        activity=float(wgt.sum()), kz=kz, theta=theta,
                        gamma=gamma,
                        energy_up=bool(kz < 0) if np.isfinite(kz) else None))
    return scs


# ----------------------------------------------------------------------
# CTD parsing and interface detection (metric M6)
# ----------------------------------------------------------------------
def read_cnv(path):
    """Minimal SeaBird .cnv reader: returns dict of columns + header meta."""
    opener = gzip.open if path.endswith('.gz') else open
    names, rows, meta = [], [], {}
    with opener(path, 'rt', errors='ignore') as fh:
        for line in fh:
            if line.startswith('*') or line.startswith('#'):
                m = re.match(r'# name (\d+) = ([^:]+):', line)
                if m:
                    names.append(m.group(2).strip())
                for key, pat in [('lat', r'NMEA Latitude = (.+)'),
                                 ('lon', r'NMEA Longitude = (.+)'),
                                 ('date', r'NMEA UTC \(Time\) = (.+)')]:
                    mm = re.search(pat, line)
                    if mm:
                        meta[key] = mm.group(1).strip()
            else:
                parts = line.split()
                if len(parts) == len(names):
                    rows.append(parts)
    A = np.array(rows, float)
    return {n: A[:, i] for i, n in enumerate(names)}, meta


def ctd_profile(cols, pmax=None):
    """Downcast 1-dbar binned p, T, SP from a .cnv column dict."""
    p = cols['prDM']; T = cols['t090C']; C = cols['c0S/m'] * 10  # mS/cm
    flag = cols.get('flag', np.zeros_like(p))
    good = (flag == 0) & np.isfinite(p) & np.isfinite(T) & (p > 1)
    i_max = int(np.argmax(p))
    down = np.zeros_like(p, bool); down[:i_max + 1] = True
    sel = good & down
    p, T, C = p[sel], T[sel], C[sel]
    import gsw
    SP = gsw.SP_from_C(C, T, p)
    pb = np.arange(2, (pmax or p.max()) , 1.0)
    Tb = np.interp(pb, *_binned(p, T))
    Sb = np.interp(pb, *_binned(p, SP))
    return pb, Tb, Sb


def _binned(p, x, dp=1.0):
    pb = np.arange(np.floor(p.min()), np.ceil(p.max()) + dp, dp)
    idx = np.digitize(p, pb)
    xm = np.array([x[idx == i].mean() if np.any(idx == i) else np.nan
                   for i in range(1, len(pb))])
    pc = 0.5 * (pb[1:] + pb[:-1])
    m = np.isfinite(xm)
    return pc[m], xm[m]


def n2_profile(pb, Tb, Sb, lat):
    import gsw
    SA = gsw.SA_from_SP(Sb, pb, 0.0, lat)
    CT = gsw.CT_from_t(SA, Tb, pb)
    N2, pmid = gsw.Nsquared(SA, CT, pb, lat)
    return pmid, N2


def interface_sc(pmid, N2, scales=(4, 8, 16, 32)):
    """Multi-scale interface detection: at each Gaussian smoothing scale,
    the N^2 maximum gives a candidate; the SC is the scale-stable cluster
    (median depth, spread = width attribute).  Returns depth, width, and
    the per-scale candidates."""
    from scipy.ndimage import gaussian_filter1d
    cands = []
    for s in scales:
        sm = gaussian_filter1d(np.nan_to_num(N2, nan=0.0), s)
        cands.append(pmid[int(np.argmax(sm))])
    cands = np.array(cands)
    return float(np.median(cands)), float(cands.std()), cands
