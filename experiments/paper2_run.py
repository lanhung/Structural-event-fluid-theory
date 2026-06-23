"""Reproduce all figures and tables of the SEFT real-data catalogue paper.

Usage:  python experiments/paper2_run.py [p1 p2 ... p8 | all]
Figures -> paper2/figs/, numbers -> paper2/results_paper2.json.
Run data/fetch_data.py first (downloads + SHA-256 verification).
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from seft.ocean import (load_adcp, rotary_spectrum, sine_multitaper,
                        morlet_cwt, band_demod, kz_omega_spectrum,
                        detect_lines, match_lines, band_scs, TIDES,
                        read_cnv, ctd_profile, n2_profile, interface_sc)
from seft.classify import doppler_selfcal

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10.5, 'figure.dpi': 150,
    'axes.grid': True, 'grid.alpha': 0.25, 'mathtext.fontset': 'dejavuserif',
    'axes.titlesize': 10.5, 'legend.fontsize': 8.5,
})

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
FIGS = os.path.join(HERE, '..', 'paper2', 'figs')
os.makedirs(FIGS, exist_ok=True)
RES = os.path.join(HERE, '..', 'paper2', 'results_paper2.json')
R = json.load(open(RES)) if os.path.exists(RES) else {}


def _save(name):
    plt.savefig(os.path.join(FIGS, name), bbox_inches='tight')
    plt.close()


def _dump():
    json.dump(R, open(RES, 'w'), indent=2, default=float)


def _adcp():
    U, V, depth, t, H, gap = load_adcp(os.path.join(DATA, 'demo_adcp.nc'))
    td = (t - t[0]).astype('timedelta64[s]').astype(float) / 86400.0
    return U + 1j * V, depth, t, td, H, gap


# ======================================================================
# P1 — the record: 132 days of upper-ocean velocity at one mooring
# ======================================================================
def p1():
    print('[P1] record overview')
    w, depth, t, td, H, gap = _adcp()
    from scipy.signal import butter, filtfilt
    b, a = butter(4, 0.5, fs=24.0, btype='low')        # cpd cutoff
    w_lp = filtfilt(b, a, w, axis=1)
    R['p1'] = dict(n_days=float(td[-1]), dt_h=1.0, nz=int(w.shape[0]),
                   depth_min=float(depth.min()), depth_max=float(depth.max()),
                   H=H, gap_pct=100 * gap,
                   speed_std=float(np.std(np.abs(w))),
                   subinertial_share=None)
    fig, ax = plt.subplots(3, 1, figsize=(13.5, 8.2), sharex=True)
    vm = 0.8
    for a_, fld, ti in [
            (ax[0], w.real, '(a) zonal velocity $u(z,t)$ [m s$^{-1}$]'),
            (ax[1], w_lp.real, '(b) subinertial ($<0.5$ cpd) component'),
            (ax[2], (w - w_lp).real,
             '(c) superinertial residual: tides and waves')]:
        im = a_.pcolormesh(t, -depth, fld, cmap='RdBu_r', vmin=-vm, vmax=vm,
                           shading='nearest')
        a_.set_ylabel('z (m)'); a_.set_title(ti, loc='left'); a_.grid(False)
        plt.colorbar(im, ax=a_, pad=0.01)
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    e_lp = np.var(w_lp); e_tot = np.var(w)
    R['p1']['subinertial_share'] = float(100 * e_lp / e_tot)
    plt.tight_layout(); _save('p1_record.png'); _dump()
    print('   %.0f d, %d bins %.0f-%.0f m, gaps %.2f%%, subinertial %.1f%%'
          % (td[-1], w.shape[0], depth.min(), depth.max(), 100 * gap,
             R['p1']['subinertial_share']))


# ======================================================================
# P2 — frequency manifold: astronomical lines, vortical ridge, mixed
# ======================================================================
def p2():
    print('[P2] rotary spectrum + line manifold')
    w, depth, t, td, H, gap = _adcp()
    f, Pccw, Pcw = rotary_spectrum(w, dt_days=1 / 24)
    PT = Pccw + Pcw
    idx = detect_lines(f, PT, n=12)
    matches = match_lines(f[idx], tol_pct=1.5)
    nyq_lat = None
    lines_tab = []
    for (name, fo, ft, err), i in zip(matches, idx):
        ratio = Pcw[i] / max(Pccw[i], 1e-12)
        implied = None
        if name:
            label = 'wave:tide'
        elif fo < 0.15:
            label = 'vortical'
        else:
            label = 'mixed'
            if 0.2 < fo < 2.0:
                implied = float(np.degrees(np.arcsin(min(fo / 2.0055, 1.0))))
            if 0.2 < fo < 1.0 and nyq_lat is None:
                nyq_lat = implied        # subdiurnal NI candidate only
        lines_tab.append(dict(f=float(fo), period_h=float(24 / fo),
                              name=name or '-', f_astr=float(ft) if name else None,
                              err_pct=float(err) if name else None,
                              cw_ccw=float(ratio), label=label,
                              implied_lat=implied))
    sub = f < 0.15
    R['p2'] = dict(lines=lines_tab,
                   subinertial_pct=float(100 * PT[sub].sum() / PT.sum()),
                   rayleigh_cpd=float(1 / td[-1]),
                   implied_lat_if_NI=nyq_lat)
    print('   subinertial %.1f%%; mixed-line implied |lat| if NI: %s'
          % (R['p2']['subinertial_pct'],
             f"{nyq_lat:.1f}" if nyq_lat else 'n/a'))

    # multitaper of depth-mean for the inset
    wm = w.mean(axis=0)
    fmt, Pmt_ccw, Pmt_cw = sine_multitaper(wm, 1 / 24, K=8)

    fig = plt.figure(figsize=(13.8, 4.8))
    ax = fig.add_subplot(1, 2, 1)
    ax.loglog(f, Pccw, color='tab:blue', lw=1.0, label='CCW (Hann)')
    ax.loglog(f, Pcw, color='tab:red', lw=1.0, label='CW (Hann)')
    ax.loglog(fmt, (Pmt_ccw + Pmt_cw), color='k', lw=0.8, alpha=0.6,
              label='multitaper total')
    for nm, ft in TIDES.items():
        ax.axvline(ft, color='gray', lw=0.5, ls=':')
    for L in lines_tab:
        c = dict(**{'wave:tide': 'tab:green', 'vortical': 'tab:purple',
                    'mixed': 'tab:orange'})[L['label']]
        ax.plot(L['f'], np.interp(L['f'], f, PT), 'v', color=c, ms=8)
    ax.set_xlabel('frequency (cpd)'); ax.set_ylabel('rotary power')
    ax.set_title('(a) depth-mean rotary spectrum; detected SC lines')
    ax.legend(loc='lower left'); ax.set_xlim(8e-3, 12)
    ax = fig.add_subplot(1, 2, 2)
    tide_lines = [L for L in lines_tab if L['name'] != '-']
    names = [L['name'] for L in tide_lines]
    errs = [L['err_pct'] for L in tide_lines]
    ax.bar(names, errs, color='tab:green', alpha=0.85)
    ax.axhline(100 * R['p2']['rayleigh_cpd'] / 1.93, color='k', ls='--',
               label='Rayleigh limit at M2')
    ax.set_ylabel('frequency error (%)')
    ax.set_title('(b) detected lines vs astronomical frequencies')
    ax.legend()
    plt.tight_layout(); _save('p2_manifold.png'); _dump()


# ======================================================================
# P3 — joint (kz, omega) spectrum and vertical-propagation quadrants
# ======================================================================
def p3():
    print('[P3] (kz, omega) spectrum')
    w, depth, t, td, H, gap = _adcp()
    kz, f, P = kz_omega_spectrum(w, depth, 1 / 24)
    R['p3'] = {}

    def band_updown(f0, hw):
        sel = (np.abs(f[None, :]) > f0 - hw) & (np.abs(f[None, :]) < f0 + hw)
        selp = sel & (np.sign(kz)[:, None] * np.sign(f)[None, :] > 0)  # up-phase
        seln = sel & (np.sign(kz)[:, None] * np.sign(f)[None, :] < 0)
        return float(P[selp].sum()), float(P[seln].sum())

    for nm, f0 in [('M2', 1.9323), ('diurnal', 1.0), ('line0568', 0.568)]:
        up, dn = band_updown(f0, 0.04)
        R['p3'][nm] = dict(up_phase=up, down_phase=dn,
                           down_energy_frac=up / (up + dn))
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))
    Pp = P.copy(); Pp[Pp <= 0] = Pp[Pp > 0].min()
    im = ax[0].pcolormesh(f, kz * 1000, np.log10(Pp), cmap='magma',
                          shading='nearest')
    for f0 in [1.9323, 1.0, 0.568]:
        for s in (+1, -1):
            ax[0].axvline(s * f0, color='c', lw=0.6, ls=':')
    ax[0].set_xlim(-3, 3); ax[0].set_ylim(-8, 8); ax[0].grid(False)
    ax[0].set_xlabel(r'$\omega$ (cpd)'); ax[0].set_ylabel(r'$k_z$ (cpkm)')
    ax[0].set_title(r'(a) joint $(k_z,\omega)$ spectrum; quadrants ='
                    ' vertical phase sense')
    plt.colorbar(im, ax=ax[0], pad=0.01, label=r'$\log_{10}$ power')
    names = ['M2', 'diurnal', 'line0568']
    fr = [R['p3'][n]['down_energy_frac'] for n in names]
    ax[1].bar(names, 100 * np.array(fr), color='tab:blue', alpha=0.85)
    ax[1].axhline(50, color='k', ls='--')
    ax[1].set_ylabel('% energy with downward propagation\n(upward phase)')
    ax[1].set_title('(b) band-integrated quadrant asymmetry')
    plt.tight_layout(); _save('p3_kzomega.png'); _dump()
    print('   M2 downward-energy fraction: %.0f%%'
          % (100 * R['p3']['M2']['down_energy_frac']))


# ======================================================================
# P4 — time-resolved M2 internal-tide catalogue (complex demodulation)
# ======================================================================
def p4():
    print('[P4] M2 SC catalogue')
    w, depth, t, td, H, gap = _adcp()
    A_ccw, A_cw = band_demod(w, 1 / 24, TIDES['M2'], half_bw_cpd=0.05)
    A = A_ccw if np.mean(np.abs(A_ccw) ** 2) > np.mean(np.abs(A_cw) ** 2) \
        else A_cw
    scs = band_scs(A, depth, td)
    kzs = np.array([s['kz'] for s in scs if np.isfinite(s['kz'])])
    lam = 2 * np.pi / np.abs(kzs)
    up_energy = np.mean(kzs > 0)        # up-phase => down-energy; invert
    R['p4'] = dict(n_sc=len(scs),
                   median_lambda_z=float(np.median(lam)),
                   frac_down_energy=float(up_energy),
                   gamma_mean=float(np.mean([s['gamma'] for s in scs])),
                   sigma_t_med=float(np.median([s['sigma_t'] for s in scs])))
    # spring-neap: combined semidiurnal envelope vs M2/S2 beat
    Ac_sd, Aw_sd = band_demod(w, 1 / 24, 1.966, half_bw_cpd=0.07)
    env = (np.abs(Ac_sd) + np.abs(Aw_sd)).mean(axis=0)
    beat_T = 1 / (TIDES['S2'] - TIDES['M2'])
    ph = 2 * np.pi * td / beat_T
    X = np.vstack([np.cos(ph), np.sin(ph), np.ones_like(ph)]).T
    coef, *_ = np.linalg.lstsq(X, env, rcond=None)
    fit = X @ coef
    r_sn = float(np.corrcoef(env, fit)[0, 1])
    R['p4']['springneap_r'] = r_sn
    R['p4']['beat_period_d'] = float(beat_T)

    fig = plt.figure(figsize=(14.5, 8.0))
    ax = fig.add_subplot(2, 1, 1)
    im = ax.pcolormesh(t, -depth, np.abs(A), cmap='viridis',
                       shading='nearest')
    for s in scs:
        ax.plot(t[0] + np.timedelta64(int(s['tbar'] * 86400), 's'),
                -s['zbar'], 'o', ms=4 + 6 * (s['activity'] /
                max(x['activity'] for x in scs)),
                mfc='none', mec='w' if s['energy_up'] is False else 'r',
                mew=1.4)
        # red = downward energy (kz>0, upward phase); white = upward energy
    ax.set_ylabel('z (m)'); ax.grid(False)
    ax.set_title('(a) M2 demodulated amplitude $|A|(z,t)$ with SC centroids '
                 '(red = upward energy / downward phase)')
    plt.colorbar(im, ax=ax, pad=0.01, label='m s$^{-1}$')
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax = fig.add_subplot(2, 3, 4)
    ax.plot(td, env, 'b-', lw=1.2, label='depth-mean $|A_{M2}|$')
    ax.plot(td, fit, 'r--', lw=1.6,
            label=f'M2-S2 beat fit ({beat_T:.1f} d), r={r_sn:.2f}')
    ax.set_xlabel('days'); ax.set_ylabel('m s$^{-1}$')
    ax.set_title('(b) spring-neap modulation'); ax.legend()
    ax = fig.add_subplot(2, 3, 5)
    ax.hist(2 * np.pi / kzs[np.abs(kzs) > 1e-4] / 1.0, bins=21,
            color='tab:blue', alpha=0.8)
    ax.set_xlabel(r'signed vertical wavelength $2\pi/k_z$ (m)')
    ax.set_title('(c) resolved-$k_z$ SCs;\nmedian $|\\lambda_z|$ = %.0f m'
                 % R['p4']['median_lambda_z'])
    ax = fig.add_subplot(2, 3, 6)
    g = [s['gamma'] for s in scs]
    ax.hist(g, bins=15, color='tab:green', alpha=0.8)
    ax.set_xlabel(r'coherence quality $\gamma$')
    ax.set_title('(d) SC coherence; mean %.2f' % R['p4']['gamma_mean'])
    plt.tight_layout(); _save('p4_m2catalogue.png'); _dump()
    print('   %d SCs; median lambda_z %.0f m; down-energy %.0f%%; '
          'spring-neap r=%.2f' % (len(scs), R['p4']['median_lambda_z'],
                                  100 * up_energy, r_sn))


# ======================================================================
# P5 — real-data reconstruction: time-resolved SCs vs harmonic constants
# ======================================================================
def p5():
    print('[P5] reconstruction vs harmonic baseline')
    w, depth, t, td, H, gap = _adcp()
    from scipy.signal import butter, filtfilt
    b, a = butter(4, 0.5, fs=24.0, btype='high')
    x = filtfilt(b, a, w, axis=1)            # superinertial target field
    nz, nt = x.shape
    norm = np.linalg.norm(x)
    line_sets = [['M2'], ['M2', 'S2'], ['M2', 'S2', 'K1', 'O1'],
                 ['M2', 'S2', 'K1', 'O1', 'M4', 'M6']]

    def harmonic_eps(names):
        cols = []
        for nm in names:
            ph = 2 * np.pi * TIDES[nm] * td
            cols += [np.exp(1j * ph), np.exp(-1j * ph)]
        Xd = np.array(cols).T                       # (nt, 2L)
        C, *_ = np.linalg.lstsq(Xd, x.T, rcond=None)
        eps = np.linalg.norm(x.T - Xd @ C) / norm
        return float(eps), 2 * Xd.shape[1] * nz      # scalars: complex coef

    def seft_eps(names, hw=0.03):
        rec = np.zeros_like(x)
        n_par = 0
        for nm in names:
            Ac, Aw = band_demod(w, 1 / 24, TIDES[nm], half_bw_cpd=hw)
            ph = np.exp(2j * np.pi * TIDES[nm] * td)
            rec += (Ac * ph + Aw * np.conj(ph))
            n_par += 2 * 2 * nz * int(np.ceil(td[-1] * 2 * hw)) + 2
        eps = float(np.linalg.norm(x - rec) / norm)
        return eps, n_par, rec

    def fourier_eps_budget(Ms):
        F = np.fft.fft(x, axis=1)
        mag = np.abs(F).ravel()
        order = np.argsort(mag)[::-1]
        tot = (mag ** 2).sum()
        cum = np.cumsum(mag[order] ** 2)
        return [(float(np.sqrt(max(0, 1 - cum[M - 1] / tot))), 4 * M)
                for M in Ms]

    rows = []
    for names in line_sets:
        e1, n1 = harmonic_eps(names)
        e2, n2, _ = seft_eps(names)
        rows.append(dict(lines='+'.join(names), eps_harm=e1, par_harm=n1,
                         eps_seft=e2, par_seft=n2))
    four = fourier_eps_budget([50, 200, 1000, 5000, 20000])

    # band-restricted skill: where the lines live, who tracks them better?
    fgrid = np.fft.fftfreq(nt, 1 / 24)
    Gband = ((np.abs(np.abs(fgrid) - 1.945)) < 0.115).astype(float)
    xb = np.fft.ifft(np.fft.fft(x, axis=1) * Gband, axis=1)
    nb = np.linalg.norm(xb)
    names2 = ['M2', 'S2']
    ph2 = []
    for nm in names2:
        p_ = 2 * np.pi * TIDES[nm] * td
        ph2 += [np.exp(1j * p_), np.exp(-1j * p_)]
    Xd2 = np.array(ph2).T
    C2, *_ = np.linalg.lstsq(Xd2, xb.T, rcond=None)
    eps_h_band = float(np.linalg.norm(xb.T - Xd2 @ C2) / nb)
    rec2 = np.zeros_like(x)
    for nm in names2:
        Ac, Aw = band_demod(w, 1 / 24, TIDES[nm], 0.03)
        p_ = np.exp(2j * np.pi * TIDES[nm] * td)
        rec2 += Ac * p_ + Aw * np.conj(p_)
    eps_s_band = float(np.linalg.norm(xb - rec2) / nb)
    R['p5'] = dict(rows=rows, fourier=[dict(eps=e, par=p) for e, p in four],
                   band=dict(eps_harm=eps_h_band, eps_seft=eps_s_band,
                             window_cpd=[1.83, 2.06]))
    print('   full-field:',
          [(r['lines'], round(r['eps_harm'], 3), round(r['eps_seft'], 3))
           for r in rows])
    print('   semidiurnal band: harm %.3f vs seft %.3f'
          % (eps_h_band, eps_s_band))

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
    ax[0].semilogx([r['par_harm'] for r in rows],
                   [r['eps_harm'] for r in rows], 'o-',
                   label='harmonic constants (t\\_tide-style)')
    ax[0].semilogx([r['par_seft'] for r in rows],
                   [r['eps_seft'] for r in rows], 'd-', color='crimson',
                   label='SEFT time-resolved SCs')
    ax[0].semilogx([p for _, p in four], [e for e, _ in four], '^-',
                   color='tab:green', label='best-$M$ Fourier')
    for r in rows:
        ax[0].annotate(r['lines'], (r['par_seft'], r['eps_seft']),
                       fontsize=7, xytext=(3, 4), textcoords='offset points')
    ax[0].set_xlabel('parameter budget (scalars)')
    ax[0].set_ylabel(r'$\varepsilon_{\rm rec}$ on superinertial field')
    ax[0].set_title('(a) error vs budget on 132 d of real data')
    ax[0].legend()
    # 12-day zoom at one depth
    sl = slice(40 * 24, 52 * 24)
    zid = np.argmin(np.abs(depth - 150))
    names = line_sets[-1]
    rec = np.zeros_like(x)
    for nm in names:
        Ac, Aw = band_demod(w, 1 / 24, TIDES[nm], 0.03)
        ph = np.exp(2j * np.pi * TIDES[nm] * td)
        rec += Ac * ph + Aw * np.conj(ph)
    ax[1].plot(td[sl], x[zid, sl].real, color='0.4', lw=1.0,
               label='observed (superinertial $u$)')
    ax[1].plot(td[sl], rec[zid, sl].real, 'r-', lw=1.1,
               label='6-line SEFT reconstruction')
    ax[1].set_xlabel('days'); ax[1].set_ylabel('m s$^{-1}$')
    ax[1].set_title('(b) 12-day window at z = %.0f m' % depth[zid])
    ax[1].legend()
    plt.tight_layout(); _save('p5_reconstruction.png'); _dump()


# ======================================================================
# P6 — metric M5: cross-method agreement of the line catalogue
# ======================================================================
def p6():
    print('[P6] cross-method Jaccard (M5)')
    w, depth, t, td, H, gap = _adcp()
    wm = (w - w.mean(axis=1, keepdims=True)).mean(axis=0)
    tol = 2.5 / td[-1]                      # 2.5 Rayleigh widths

    def lines_welch():
        f, Pc, Pw = rotary_spectrum(w, 1 / 24)
        idx = detect_lines(f, Pc + Pw, n=10)
        return f[idx]

    def lines_mt():
        f, Pc, Pw = sine_multitaper(wm, 1 / 24, K=8)
        idx = detect_lines(f, Pc + Pw, n=10, distance=12, prominence=0.7)
        return f[idx]

    def lines_cwt():
        fr = np.geomspace(0.05, 8, 220)
        Wt = morlet_cwt(wm, 1 / 24, fr)
        P = (np.abs(Wt) ** 2).mean(axis=1)
        from scipy.signal import find_peaks
        pk, _ = find_peaks(np.log(P), prominence=0.4)
        order = pk[np.argsort(P[pk])[::-1]][:10]
        return fr[np.sort(order)]

    sets = dict(welch=lines_welch(), multitaper=lines_mt(), cwt=lines_cwt())

    def jaccard(fa, fb):
        used = set()
        inter = 0
        for x in fa:
            j = np.argmin(np.abs(fb - x))
            if abs(fb[j] - x) < max(tol, 0.04 * x) and j not in used:
                inter += 1
                used.add(j)
        return inter / (len(fa) + len(fb) - inter)

    keys = list(sets)
    J = np.zeros((3, 3))
    Jline = np.zeros((3, 3))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            J[i, j] = jaccard(sets[a], sets[b])
            Jline[i, j] = jaccard(sets[a][sets[a] > 0.4],
                                  sets[b][sets[b] > 0.4])
    R['p6'] = dict(methods=keys, jaccard=J.round(3).tolist(),
                   jaccard_lineband=Jline.round(3).tolist(),
                   mean_offdiag=float(J[np.triu_indices(3, 1)].mean()),
                   mean_offdiag_lineband=float(
                       Jline[np.triu_indices(3, 1)].mean()))
    print('   Jaccard: full %.2f | line band (>0.4 cpd) %.2f'
          % (R['p6']['mean_offdiag'], R['p6']['mean_offdiag_lineband']))

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    im = ax[0].imshow(Jline, vmin=0, vmax=1, cmap='Greens')
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(keys)
    ax[0].set_yticks(range(3)); ax[0].set_yticklabels(keys)
    for i in range(3):
        for j in range(3):
            ax[0].text(j, i, '%.2f' % Jline[i, j], ha='center', va='center')
    ax[0].set_title('(a) line-band ($>0.4$ cpd) Jaccard overlap ($M_5$)')
    ax[0].grid(False)
    plt.colorbar(im, ax=ax[0])
    for nm, fs, mk in [('welch', sets['welch'], 'o'),
                       ('multitaper', sets['multitaper'], 's'),
                       ('cwt', sets['cwt'], '^')]:
        ax[1].plot(fs, [nm] * len(fs), mk, ms=7, alpha=0.8)
    for ft in TIDES.values():
        ax[1].axvline(ft, color='gray', lw=0.5, ls=':')
    ax[1].set_xscale('log'); ax[1].set_xlabel('frequency (cpd)')
    ax[1].set_title('(b) detected lines per method (dotted: astronomical)')
    plt.tight_layout(); _save('p6_jaccard.png'); _dump()


# ======================================================================
# P7 — the same pipeline on independent real (x, t) data
# ======================================================================
def p7():
    print('[P7] horizontal manifolds: NCEP synoptic + ERSST Rossby')
    import xarray as xr
    R['p7'] = {}
    # --- (a) NCEP 4x-daily air temperature at 45N: eastward synoptic ridge
    ds = xr.open_dataset(os.path.join(DATA, 'air_temperature.nc'))
    lat0 = 45.0
    air = ds.air.sel(lat=lat0).values            # (time, lon)
    lon = ds.lon.values
    nt, nx = air.shape
    x_m = np.deg2rad(lon - lon[0]) * 6.371e6 * np.cos(np.deg2rad(lat0))
    dx = float(np.median(np.diff(x_m)))
    dt_d = 0.25
    A = air - air.mean(axis=0, keepdims=True)
    A = A - A.mean(axis=1, keepdims=True)
    A = (A.T * np.hanning(nt)).T * np.hanning(nx)
    F = np.fft.fft2(A.T)                          # (x, t)
    k = 2 * np.pi * np.fft.fftfreq(nx, dx)        # rad/m
    om = -2 * np.pi * np.fft.fftfreq(nt, dt_d)    # rad/day
    P = np.abs(F) ** 2
    # ridge points: for each omega in band, k of max power, eastward only
    band = (om > 2 * np.pi * 0.08) & (om < 2 * np.pi * 0.7)
    kp = k[(k > 0)]
    Pe = P[k > 0][:, band]
    krid = kp[np.argmax(Pe, axis=0)]
    orid = om[band]
    pts = np.vstack([krid, orid]).T
    U_est, ninl = doppler_selfcal(pts, Umax=30 * 86400 / 1.0,  # m/day units
                                  tol=2 * np.pi * 0.06, refine_tol=2 * np.pi * 0.08)
    U_ms = U_est / 86400.0
    era = xr.open_dataset(os.path.join(DATA, 'eraint_uvz.nc'))
    sel = dict(latitude=lat0, method='nearest')
    u = {f'u{lev}_{int(m)}': float(era.u.sel(level=lev, month=m, **sel)
                                   .mean('longitude').values)
         for lev in (500, 850) for m in era.month.values}
    R['p7']['ncep'] = dict(lat=lat0, U_est_ms=float(U_ms), era=u,
                           in_winter_bracket=bool(
                               u['u850_1'] <= U_ms <= u['u500_1']))
    print('   NCEP ridge U=%.1f m/s; ERA Jan 850/500 = %.1f/%.1f, '
          'Jul = %.1f/%.1f' % (U_ms, u['u850_1'], u['u500_1'],
                               u['u850_7'], u['u500_7']))

    # --- (b) ERSST equatorial Pacific: westward interannual ridge
    ds2 = xr.open_dataset(os.path.join(DATA, 'ersstv5.nc'))
    sst = ds2.sst.where((ds2.lat >= -2) & (ds2.lat <= 2),
                        drop=True).mean('lat')      # lat stored descending
    sst = sst.sel(lon=slice(140, 280))
    S = sst.values                                 # (time, lon)
    lon2 = sst.lon.values
    S = S - np.nanmean(S, axis=0, keepdims=True)
    mon = np.arange(S.shape[0]) % 12
    for m in range(12):
        S[mon == m] -= np.nanmean(S[mon == m], axis=0, keepdims=True)
    S = np.nan_to_num(S)
    nt2, nx2 = S.shape
    x2 = np.deg2rad(lon2 - lon2[0]) * 6.371e6
    dx2 = float(np.median(np.diff(x2)))
    Sw = (S.T * np.hanning(nt2)).T * np.hanning(nx2)
    F2 = np.fft.fft2(Sw.T)
    k2 = 2 * np.pi * np.fft.fftfreq(nx2, dx2)
    om2 = -2 * np.pi * np.fft.fftfreq(nt2, 30.44)  # rad/day
    P2 = np.abs(F2) ** 2
    kk2, oo2 = np.meshgrid(k2, om2, indexing='ij')
    band2 = ((np.abs(oo2) > 2 * np.pi / (6 * 365)) &
             (np.abs(oo2) < 2 * np.pi / 365))
    eW = float(P2[(kk2 < -1e-9) & band2].sum())
    eE = float(P2[(kk2 > 1e-9) & band2].sum())
    e0 = float(P2[(np.abs(kk2) <= 1e-9) & band2].sum())
    selr = ((kk2 < -0.15e-6) & (kk2 > -1.0e-6) &
            (oo2 > 2 * np.pi / (5 * 365)) & (oo2 < 2 * np.pi / (1.2 * 365)))
    cset = (oo2[selr] / kk2[selr]) / 86400.0
    wtop = np.argsort(P2[selr])[::-1][:40]
    c_w = float(np.median(cset[wtop]))
    c_iqr = [float(np.percentile(cset[wtop], q)) for q in (25, 75)]
    R['p7']['ersst'] = dict(c_west_ms=c_w, c_iqr=c_iqr,
                            west_pct=100 * eW / (eW + eE + e0),
                            east_pct=100 * eE / (eW + eE + e0),
                            k0_pct=100 * e0 / (eW + eE + e0),
                            theory_n1_ms=-0.93)
    print('   ERSST: standing %.0f%%, westward %.0f%%; ridge c = %.2f '
          '[%.2f, %.2f] m/s' % (R['p7']['ersst']['k0_pct'],
                                R['p7']['ersst']['west_pct'], c_w,
                                c_iqr[0], c_iqr[1]))

    fig, ax = plt.subplots(1, 2, figsize=(13.8, 5.0))
    Pp = np.fft.fftshift(P)
    ks = np.fft.fftshift(k) * 1e6                  # rad/Mm
    os_ = np.fft.fftshift(om)
    im = ax[0].pcolormesh(ks, os_, np.log10(Pp.T + Pp.max() * 1e-8),
                          cmap='magma', shading='nearest')
    kk = np.linspace(0, ks.max(), 50)
    ax[0].plot(kk, U_ms * 86400 / 1e6 * kk, 'c--', lw=2,
               label=f'advection ridge $\\hat U$={U_ms:.1f} m/s')
    ax[0].set_xlim(-15, 15); ax[0].set_ylim(-5, 5); ax[0].grid(False)
    ax[0].set_xlabel('$k$ (rad Mm$^{-1}$)')
    ax[0].set_ylabel('$\\omega$ (rad day$^{-1}$)')
    ax[0].set_title('(a) NCEP 45N $(k,\\omega)$: synoptic eastward ridge')
    ax[0].legend(loc='upper left')
    plt.colorbar(im, ax=ax[0], pad=0.01)
    Pp2 = np.fft.fftshift(P2)
    ks2 = np.fft.fftshift(k2) * 1e6
    os2 = np.fft.fftshift(om2) * 365            # rad/yr
    im = ax[1].pcolormesh(ks2, os2, np.log10(Pp2.T + Pp2.max() * 1e-8),
                          cmap='magma', shading='nearest')
    for c in [c_w, -0.93]:
        ax[1].plot(ks2, c * 86400 * 365 / 1e6 * ks2, ls='--', lw=1.4,
                   label=('ridge fit c = %.2f m/s' % c) if c == c_w
                   else 'free $n{=}1$ Rossby $-0.93$ m/s')
    ax[1].set_xlim(-1.2, 1.2); ax[1].set_ylim(-4, 4); ax[1].grid(False)
    ax[1].set_xlabel('$k$ (rad Mm$^{-1}$)'); ax[1].set_ylabel('$\\omega$ (rad yr$^{-1}$)')
    ax[1].set_title('(b) ERSST equatorial Pacific: westward interannual ridge')
    ax[1].legend(loc='lower left', fontsize=7.5)
    plt.tight_layout(); _save('p7_horizontal.png'); _dump()


# ======================================================================
# P8 — metric M6: interface SC vs classical thermocline on a real cast
# ======================================================================
def p8():
    print('[P8] CTD interface (M6)')
    cols, meta = read_cnv(os.path.join(DATA, 'cast.cnv.gz'))
    lat = 28.25
    pb, Tb, Sb = ctd_profile(cols)
    pmid, N2 = n2_profile(pb, Tb, Sb, lat)
    classic = float(pmid[int(np.argmax(np.nan_to_num(N2)))])
    sc_depth, sc_width, cands = interface_sc(pmid, N2)
    R['p8'] = dict(meta=meta, classic_maxN2_dbar=classic,
                   sc_depth_dbar=sc_depth, sc_width_dbar=sc_width,
                   agreement_dbar=abs(classic - sc_depth),
                   cast_max_p=float(pb.max()))
    print('   classic %.0f dbar | SC %.0f +- %.0f dbar' %
          (classic, sc_depth, sc_width))

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 5.2), sharey=True)
    ax[0].plot(Tb, pb, 'b-'); ax[0].set_xlabel('T (degC)')
    ax[0].set_ylabel('pressure (dbar)'); ax[0].invert_yaxis()
    ax[0].set_title('(a) temperature')
    ax[1].plot(Sb, pb, 'g-'); ax[1].set_xlabel('SP')
    ax[1].set_title('(b) salinity')
    ax[2].semilogx(np.clip(N2, 1e-8, None), pmid, 'k-', lw=1)
    ax[2].axhline(classic, color='tab:orange', lw=2,
                  label='classical max-$N^2$: %.0f dbar' % classic)
    ax[2].axhspan(sc_depth - sc_width, sc_depth + sc_width, color='tab:blue',
                  alpha=0.25, label='interface SC: %.0f$\\pm$%.0f dbar'
                  % (sc_depth, sc_width))
    for c in cands:
        ax[2].plot(np.nanmax(N2) * 0.5, c, 'b.', ms=6)
    ax[2].set_xlabel('$N^2$ (s$^{-2}$)')
    ax[2].set_title('(c) interface detection ($M_6$)')
    ax[2].legend(fontsize=8)
    ax[2].set_ylim(min(900, pb.max()), 0)
    plt.suptitle('SeaBird-911 cast, Gulf of Mexico '
                 '(28$^\\circ$15$^\\prime$N 89$^\\circ$15$^\\prime$W, '
                 '11 Jul 2012)', y=1.02)
    plt.tight_layout(); _save('p8_ctd.png'); _dump()


# ======================================================================
if __name__ == '__main__':
    todo = sys.argv[1:] or ['all']
    fns = dict(p1=p1, p2=p2, p3=p3, p4=p4, p5=p5, p6=p6, p7=p7, p8=p8)
    if 'all' in todo:
        todo = list(fns)
    for name in todo:
        fns[name]()
    print('\nresults ->', RES)
