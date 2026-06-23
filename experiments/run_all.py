"""Reproduce all figures and tables of the SEFT paper.

Usage:  python experiments/run_all.py [fig1 fig2 ... fig7 | all]
Figures are written to paper/figs/, key numbers to paper/results_paper.json.
Total runtime on one CPU core: ~5 minutes (fig6 and fig7 contain DNS runs).
"""
import json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from seft.spectral import Spectral2D, fk_spectrum, top_peaks
from seft.classify import doppler_selfcal, manifold_classify, match_truth
from seft.mp import mp_gabor, pod_eps, dmd_recon_eps, fourier_eps
from seft.metrics import eps_rec, auroc, roc_curve, f1_score, interval_skill

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10.5, 'figure.dpi': 150,
    'axes.grid': True, 'grid.alpha': 0.25, 'mathtext.fontset': 'dejavuserif',
    'axes.titlesize': 10.5, 'legend.fontsize': 8.5,
})

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, '..', 'paper', 'figs')
os.makedirs(FIGS, exist_ok=True)
RES_PATH = os.path.join(HERE, '..', 'paper', 'results_paper.json')
RESULTS = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}

NBV, MV, UTRUE = 2.0, 1.0, 0.5
Omega = lambda k: NBV * k / np.sqrt(k ** 2 + MV ** 2)


def _save(name):
    plt.savefig(os.path.join(FIGS, name), bbox_inches='tight')
    plt.close()


def _dump():
    json.dump(RESULTS, open(RES_PATH, 'w'), indent=2)


# ======================================================================
# Figure 1 — averaging blindness: fibre degeneracy demonstrated on data
# ======================================================================
def fig1():
    print('[fig1] blindness')
    rng = np.random.default_rng(11)
    N = 256
    X, Z = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    ubar = np.tanh((Z - N / 2) / 22.0)
    up = np.zeros((N, N))
    for _ in range(6):
        x0, z0 = rng.uniform(30, N - 30, 2)
        kx = rng.uniform(0.18, 0.5) * rng.choice([-1, 1])
        kz = rng.uniform(0.18, 0.5) * rng.choice([-1, 1])
        sg, th, a = rng.uniform(11, 16), rng.uniform(0, 2 * np.pi), rng.uniform(0.7, 1.1)
        up += a * np.exp(-((X - x0) ** 2 + (Z - z0) ** 2) / (4 * sg ** 2)) \
            * np.cos(kx * (X - x0) + kz * (Z - z0) + th)
    for _ in range(3):
        x0, z0 = rng.uniform(40, N - 40, 2)
        sg, a = rng.uniform(16, 22), rng.uniform(0.9, 1.2)
        up += -a * (Z - z0) / sg * np.exp(-((X - x0) ** 2 + (Z - z0) ** 2) / (2 * sg ** 2))
    up += 0.06 * rng.standard_normal((N, N))
    u = ubar + up
    s = 97
    u_s = ubar + np.roll(up, s, axis=0)

    d_mean = float(np.max(np.abs(u.mean(0) - u_s.mean(0))))
    d_var = float(np.max(np.abs(u.var(0) - u_s.var(0))))
    d_inst = float(np.linalg.norm(u - u_s) / np.linalg.norm(up))
    RESULTS['fig1'] = dict(shift=s, d_mean=d_mean, d_var=d_var, d_inst=d_inst)

    fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.7))
    vm = np.abs(u).max()
    ax[0].imshow(u.T, origin='lower', cmap='RdBu_r', vmin=-vm, vmax=vm)
    ax[0].set_title(r'(a) instantaneous field $u_0$')
    ax[1].imshow(u_s.T, origin='lower', cmap='RdBu_r', vmin=-vm, vmax=vm)
    ax[1].set_title(r'(b) $u_s$: fluctuations shifted by $s$')
    for a_ in ax[:2]:
        a_.set_xlabel('x'); a_.set_ylabel('z'); a_.grid(False)
    z = np.arange(N)
    ax[2].plot(u.mean(0), z, 'b-', lw=2.2, label=r'$\bar{u}(z)$ of $u_0$')
    ax[2].plot(u_s.mean(0), z, 'r--', lw=1.4, label=r'$\bar{u}(z)$ of $u_s$')
    ax[2].set_xlabel(r'$\bar{u}$'); ax[2].set_ylabel('z')
    ax[2].set_title(r'(c) identical means (diff $\sim 10^{-15}$)')
    ax[2].legend()
    ax[3].plot(u.var(0), z, 'b-', lw=2.2, label=r'$\overline{u^{\prime 2}}(z)$ of $u_0$')
    ax[3].plot(u_s.var(0), z, 'r--', lw=1.4, label=r'$\overline{u^{\prime 2}}(z)$ of $u_s$')
    ax[3].set_xlabel(r'$\overline{u^{\prime 2}}$'); ax[3].set_ylabel('z')
    ax[3].set_title(r'(d) identical stresses; inst. distance $=%.0f\%%$' % (100 * d_inst))
    ax[3].legend()
    plt.tight_layout(); _save('fig1_blindness.png'); _dump()


# ======================================================================
# Common synthetic wave-vortex field generator
# ======================================================================
def make_field(rng, Nx=512, Nt=512, Lx=64.0, T=64.0, eps=0.0, noise=0.25):
    x = np.linspace(0, Lx, Nx, endpoint=False)
    t = np.linspace(0, T, Nt, endpoint=False)
    X, Tt = np.meshgrid(x, t, indexing='ij')
    u = np.zeros((Nx, Nt)); truth = []
    for k in [0.5, 0.9, 1.4, 2.0]:
        w_lab = Omega(k) + UTRUE * k
        jit = np.cumsum(rng.standard_normal(Nt))
        jit = jit / max(np.std(jit), 1e-12) * eps * Omega(k)
        phase = np.cumsum(w_lab + jit) * (T / Nt)
        u += np.cos(k * X - phase[None, :] + rng.uniform(0, 2 * np.pi))
        truth.append(('wave', k, w_lab))
    for k in [1.1, 1.7, 2.6]:
        Ujit = UTRUE * (1 + eps * np.sin(2 * np.pi * Tt / T * 3 + rng.uniform(0, 2 * np.pi)))
        u += 0.9 * np.cos(k * (X - Ujit * Tt) + rng.uniform(0, 2 * np.pi))
        truth.append(('vortex', k, UTRUE * k))
    u += noise * rng.standard_normal(u.shape)
    return u, truth, Lx, T


# ======================================================================
# Figure 2 — manifold classification + Doppler self-calibration
# ======================================================================
def fig2():
    print('[fig2] manifold benchmark')
    rng = np.random.default_rng(7)
    u, truth, Lx, T = make_field(rng)
    kk, ww, Z = fk_spectrum(u, Lx, T)
    P = np.abs(Z) ** 2
    peaks = top_peaks(P, kk, ww, 7)
    U_est, n_inl = doppler_selfcal(peaks)
    dw = 2 * np.pi / T * 3
    cls = manifold_classify(peaks, U_est, Omega, dw)
    tl = match_truth(peaks, truth)
    acc = float(np.mean([c['label'] == t for c, t in zip(cls, tl)]))
    RESULTS['fig2'] = dict(U_true=UTRUE, U_est=round(U_est, 4),
                           n_inliers=n_inl, accuracy=acc,
                           delta_mean=float(np.mean([c['delta'] for c in cls])))
    print('   U_est=%.4f acc=%.2f' % (U_est, acc))

    fig = plt.figure(figsize=(15.5, 4.3))
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(u.T, origin='lower', aspect='auto', extent=[0, Lx, 0, T], cmap='RdBu_r')
    ax.set_xlabel('x'); ax.set_ylabel('t'); ax.grid(False)
    ax.set_title('(a) synthetic field: 4 wave + 3 vortical SCs + noise')
    ax = fig.add_subplot(1, 3, 2)
    ksh, wsh = np.fft.fftshift(kk), np.fft.fftshift(ww)
    ax.imshow(np.log10(np.fft.fftshift(P).T + 1), origin='lower', aspect='auto',
              extent=[ksh.min(), ksh.max(), wsh.min(), wsh.max()], cmap='magma')
    kp = np.linspace(0.05, 3.2, 200)
    ax.plot(kp, Omega(kp) + U_est * kp, 'c-', lw=2,
            label=r'wave manifold $\omega=\Omega(k)+\hat{U}k$')
    ax.plot(kp, U_est * kp, color='lime', lw=2, ls='--',
            label=r'advection ridge $\omega=\hat{U}k$')
    for c in cls:
        mk = 'o' if c['label'] == 'wave' else ('s' if c['label'] == 'vortex' else '^')
        ec = 'cyan' if c['label'] == 'wave' else ('lime' if c['label'] == 'vortex' else 'white')
        ax.plot(c['k'], c['w'], mk, mfc='white', mec=ec, ms=8, mew=2)
    ax.set_xlim(0, 3.2); ax.set_ylim(-1, 4); ax.grid(False)
    ax.set_xlabel('k'); ax.set_ylabel(r'$\omega$ (laboratory frame)')
    ax.set_title(r'(b) $(k,\omega)$ spectrum; $\hat{U}=%.3f$ (truth %.1f)' % (U_est, UTRUE))
    ax.legend(loc='upper left')
    ax = fig.add_subplot(1, 3, 3)
    idx = np.arange(len(cls))
    ax.bar(idx - 0.2, [np.log10(c['d_wave'] + 1e-2) for c in cls], 0.38,
           color='tab:blue', alpha=0.8, label=r'$\delta_{\rm wave}$')
    ax.bar(idx + 0.2, [np.log10(c['d_vort'] + 1e-2) for c in cls], 0.38,
           color='tab:red', alpha=0.8, label=r'$\delta_{\rm vort}$')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('SC index'); ax.set_ylabel(r'$\log_{10}\delta$')
    ax.set_title('(c) manifold distances: accuracy %d%%' % round(100 * acc))
    ax.legend()
    plt.tight_layout(); _save('fig2_manifold.png'); _dump()


# ======================================================================
# Figure 3 — sparse-array and noise stress test
# ======================================================================
def fig3():
    print('[fig3] sparse arrays')
    rng = np.random.default_rng(5)
    Lx, T, Nt = 64.0, 64.0, 512
    t = np.linspace(0, T, Nt, endpoint=False)
    Ns_list = [16, 24, 32, 48, 64, 128]
    snr_list = [np.inf, 10.0, 3.0, 1.0]
    truth_all = [('wave', k, Omega(k) + UTRUE * k) for k in [0.5, 0.9, 1.4, 2.0]] + \
                [('vortex', k, UTRUE * k) for k in [1.1, 1.7, 2.6]]
    sig_amp = np.sqrt(4 * 0.5 + 3 * 0.9 ** 2 / 2)   # rms of the clean signal
    ACC = np.full((len(snr_list), len(Ns_list)), np.nan)
    UERR = np.full_like(ACC, np.nan)
    NRES = np.zeros(len(Ns_list), int)
    for jn, Ns in enumerate(Ns_list):
        xs = np.linspace(0, Lx, Ns, endpoint=False)
        knyq = np.pi / (Lx / Ns)
        resolvable = [tr for tr in truth_all if tr[1] < 0.95 * knyq]
        NRES[jn] = len(resolvable)
        for js, snr in enumerate(snr_list):
            X, Tt = np.meshgrid(xs, t, indexing='ij')
            u = np.zeros((Ns, Nt))
            for typ, k, wl in truth_all:
                amp = 1.0 if typ == 'wave' else 0.9
                ph = rng.uniform(0, 2 * np.pi)
                u += amp * np.cos(k * X - wl * Tt + ph)
            if np.isfinite(snr):
                u += (sig_amp / snr) * rng.standard_normal(u.shape)
            kk, ww, Z = fk_spectrum(u, Lx, T)
            P = np.abs(Z) ** 2
            peaks = top_peaks(P, kk, ww, len(resolvable))
            U_est, _ = doppler_selfcal(peaks)
            dw = 2 * np.pi / T * 3
            cls = manifold_classify(peaks, U_est, Omega, dw)
            tl = match_truth(peaks, resolvable)
            ACC[js, jn] = np.mean([c['label'] == t_ for c, t_ in zip(cls, tl)])
            UERR[js, jn] = abs(U_est - UTRUE) / UTRUE
    RESULTS['fig3'] = dict(Ns=Ns_list, snr=[str(s) for s in snr_list],
                           n_resolvable=NRES.tolist(),
                           acc=np.round(ACC, 3).tolist(),
                           uerr=np.round(UERR, 3).tolist())

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
    im0 = ax[0].imshow(ACC * 100, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')
    ax[0].set_xticks(range(len(Ns_list)))
    ax[0].set_xticklabels(['%d\n(%d/7)' % (n, r) for n, r in zip(Ns_list, NRES)])
    ax[0].set_yticks(range(len(snr_list)))
    ax[0].set_yticklabels([r'$\infty$', '10', '3', '1'])
    ax[0].set_xlabel('sensors $N_s$ (resolvable truths)'); ax[0].set_ylabel('SNR')
    ax[0].set_title('(a) classification accuracy over resolvable SCs [%]')
    for js in range(len(snr_list)):
        for jn in range(len(Ns_list)):
            ax[0].text(jn, js, '%.0f' % (100 * ACC[js, jn]), ha='center',
                       va='center', fontsize=9)
    plt.colorbar(im0, ax=ax[0]); ax[0].grid(False)
    im1 = ax[1].imshow(UERR * 100, cmap='RdYlGn_r', vmin=0, vmax=30, aspect='auto')
    ax[1].set_xticks(range(len(Ns_list))); ax[1].set_xticklabels([str(n) for n in Ns_list])
    ax[1].set_yticks(range(len(snr_list)))
    ax[1].set_yticklabels([r'$\infty$', '10', '3', '1'])
    ax[1].set_xlabel('sensors $N_s$'); ax[1].set_ylabel('SNR')
    ax[1].set_title(r'(b) Doppler self-calibration error $|\hat{U}-U|/U$ [%]')
    for js in range(len(snr_list)):
        for jn in range(len(Ns_list)):
            ax[1].text(jn, js, '%.0f' % (100 * UERR[js, jn]), ha='center',
                       va='center', fontsize=9)
    plt.colorbar(im1, ax=ax[1]); ax[1].grid(False)
    plt.tight_layout(); _save('fig3_array.png'); _dump()


# ======================================================================
# Figure 4 — phase-preserving reconstruction vs modal baselines
# ======================================================================
def fig4():
    print('[fig4] reconstruction baselines')
    rng = np.random.default_rng(3)
    Nx, Nt, Lx, T = 512, 256, 64.0, 64.0
    x = np.linspace(0, Lx, Nx, endpoint=False)
    t = np.linspace(0, T, Nt, endpoint=False)
    X, Tt = np.meshgrid(x, t, indexing='ij')
    u = np.zeros((Nx, Nt))
    cgf = lambda k: NBV * MV ** 2 / (k ** 2 + MV ** 2) ** 1.5 + UTRUE
    for k, sg, x0, a in [(0.6, 5.0, 14.0, 1.0), (1.1, 7.0, 34.0, 0.9),
                         (1.8, 6.0, 50.0, 1.0)]:
        wl = Omega(k) + UTRUE * k
        cg = cgf(k)
        dper = ((X - x0 - cg * Tt + Lx / 2) % Lx) - Lx / 2
        env = np.exp(-dper ** 2 / (2 * sg ** 2))
        u += a * env * np.cos(k * X - wl * Tt + rng.uniform(0, 2 * np.pi))
    for q, sg, x0, a in [(0.9, 8.0, 22.0, 1.0), (1.5, 6.0, 44.0, 0.9)]:
        env = np.exp(-(((X - x0 - UTRUE * Tt + Lx / 2) % Lx - Lx / 2) ** 2) / (2 * sg ** 2))
        u += a * env * np.cos(q * (X - UTRUE * Tt) + rng.uniform(0, 2 * np.pi))
    u += 0.05 * rng.standard_normal(u.shape)

    Ms = [1, 2, 4, 8, 16, 32, 64]
    e_pod = pod_eps(u, Ms)
    e_dmd = dmd_recon_eps(u, Ms)
    e_fou = fourier_eps(u, Ms)
    recon64, atoms, hist = mp_gabor(u, 64, sigmas=(10.0, 16.0, 24.0))
    e_mp = [hist[M] for M in Ms]
    sc_pod = [M * (Nx + Nt + 1) for M in Ms]
    sc_dmd = [M * (Nx + 3) for M in Ms]
    sc_fou = [4 * M for M in Ms]
    sc_mp = [9 * M for M in Ms]
    RESULTS['fig4'] = dict(Ms=Ms, eps_pod=np.round(e_pod, 3).tolist(),
                           eps_dmd=np.round(e_dmd, 3).tolist(),
                           eps_fourier=np.round(e_fou, 3).tolist(),
                           eps_mp=np.round(e_mp, 3).tolist())
    print('   eps@M=16  POD %.2f DMD %.2f Fourier %.2f MP %.2f'
          % (e_pod[4], e_dmd[4], e_fou[4], e_mp[4]))

    fig = plt.figure(figsize=(15.5, 7.6))
    ax = fig.add_subplot(2, 3, 1)
    ax.semilogx(Ms, e_pod, 'o-', label='POD (optimal per mode)')
    ax.semilogx(Ms, e_dmd, 's-', label='DMD')
    ax.semilogx(Ms, e_fou, '^-', label='Fourier (best $M$ coeff.)')
    ax.semilogx(Ms, e_mp, 'd-', color='crimson', label='SEFT matching pursuit')
    ax.set_xlabel('number of modes / atoms $M$'); ax.set_ylabel(r'$\varepsilon_{\rm rec}$')
    ax.set_title('(a) error vs mode count'); ax.legend(); ax.set_ylim(0, 1.05)
    ax = fig.add_subplot(2, 3, 2)
    ax.semilogx(sc_pod, e_pod, 'o-', label='POD')
    ax.semilogx(sc_dmd, e_dmd, 's-', label='DMD')
    ax.semilogx(sc_fou, e_fou, '^-', label='Fourier')
    ax.semilogx(sc_mp, e_mp, 'd-', color='crimson', label='SEFT MP (9 scalars/SC)')
    ax.set_xlabel('information budget (number of scalars)')
    ax.set_ylabel(r'$\varepsilon_{\rm rec}$')
    ax.set_title('(b) error vs parameter budget'); ax.legend(); ax.set_ylim(0, 1.05)
    ax = fig.add_subplot(2, 3, 3)
    ax.plot(range(len(hist)), hist, '-', color='crimson')
    ax.set_xlabel('MP iteration'); ax.set_ylabel(r'$\varepsilon_{\rm rec}$')
    ax.set_title('(c) MP residual decay (phase from $\\arg Z$)')
    vm = np.abs(u).max()
    panels = [(u, '(d) truth $u(x,t)$'),
              (None, None), (recon64, '(f) SEFT 64 atoms = 576 scalars')]
    # POD rank-4 explicit reconstruction for display
    Uu, ss, Vh = np.linalg.svd(u, full_matrices=False)
    pod4 = (Uu[:, :4] * ss[:4]) @ Vh[:4, :]
    panels[1] = (pod4, '(e) POD 4 modes = 3076 scalars')
    for i, (f, ti) in enumerate(panels):
        ax = fig.add_subplot(2, 3, 4 + i)
        ax.imshow(f.T, origin='lower', aspect='auto', extent=[0, Lx, 0, T],
                  cmap='RdBu_r', vmin=-vm, vmax=vm)
        er = eps_rec(u, f) if i else 0.0
        ax.set_title(ti + ('' if i == 0 else r',  $\varepsilon=%.2f$' % er))
        ax.set_xlabel('x'); ax.set_ylabel('t'); ax.grid(False)
    RESULTS['fig4']['eps_pod4'] = round(eps_rec(u, pod4), 3)
    RESULTS['fig4']['eps_mp64'] = round(eps_rec(u, recon64), 3)
    plt.tight_layout(); _save('fig4_reconstruction.png'); _dump()


# ======================================================================
# Figure 5 — graceful degradation, mixed class, ROC
# ======================================================================
def fig5():
    print('[fig5] degradation + ROC')
    eps_list = [0.0, 0.1, 0.2, 0.3, 0.45]
    n_seeds = 6
    dmix, rmix = 3.0, 0.6
    hard, mixed, soft, dwm = [], [], [], []
    rocs, aurocs, f1s = {}, [], []
    hist_data = {}
    for eps in eps_list:
        he = me = se = nt = 0
        dws, dmins, scores, labels = [], [], [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(100 + seed)
            u, truth, Lx, T = make_field(rng, eps=eps)
            kk, ww, Z = fk_spectrum(u, Lx, T)
            peaks = top_peaks(np.abs(Z) ** 2, kk, ww, 7)
            U_est, _ = doppler_selfcal(peaks)
            dw = 2 * np.pi / T * 3
            cls = manifold_classify(peaks, U_est, Omega, dw, dmix, rmix)
            tl = match_truth(peaks, truth)
            for c, t_ in zip(cls, tl):
                nt += 1
                dmins.append(c['delta'])
                scores.append(c['d_vort'] - c['d_wave'])   # >0 favours wave
                labels.append(t_ == 'wave')
                pred_hard = 'wave' if c['d_wave'] < c['d_vort'] else 'vortex'
                if pred_hard != t_:
                    he += 1
                if c['label'] == 'mixed':
                    me += 1
                elif c['label'] != t_:
                    se += 1
                if t_ == 'wave':
                    dws.append(c['d_wave'])
        hard.append(he / nt); mixed.append(me / nt); soft.append(se / nt)
        dwm.append(float(np.mean(dws)))
        hist_data[eps] = np.array(dmins)
        aurocs.append(auroc(scores, labels))
        f1s.append(f1_score(np.array(scores) > 0, np.array(labels)))
        rocs[eps] = roc_curve(np.array(scores), np.array(labels))
    RESULTS['fig5'] = dict(eps=eps_list, hard=np.round(hard, 3).tolist(),
                           soft=np.round(soft, 3).tolist(),
                           mixed=np.round(mixed, 3).tolist(),
                           dwave=np.round(dwm, 2).tolist(),
                           auroc=np.round(aurocs, 3).tolist(),
                           f1=np.round(f1s, 3).tolist())
    print('   AUROC:', np.round(aurocs, 3))

    fig, ax = plt.subplots(1, 4, figsize=(17.5, 3.9))
    for eps, c in zip([0.0, 0.2, 0.45], ['tab:green', 'tab:orange', 'tab:red']):
        ax[0].hist(np.log10(hist_data[eps] + 1e-2), bins=16, alpha=0.55,
                   color=c, label=r'$\epsilon=%.2f$' % eps)
    ax[0].axvline(np.log10(dmix), color='k', ls='--',
                  label=r'$\delta_{\rm mix}=%g$' % dmix)
    ax[0].set_xlabel(r'$\log_{10}\delta_{\min}$'); ax[0].set_ylabel('count')
    ax[0].set_title('(a) manifold-distance broadening'); ax[0].legend()
    ax[1].plot(eps_list, dwm, 'bo-')
    ax[1].set_xlabel(r'nonlinearity $\epsilon$')
    ax[1].set_ylabel(r'$\langle\delta_{\rm wave}\rangle$')
    ax[1].set_title('(b) monotone degradation indicator')
    ax[2].plot(eps_list, 100 * np.array(hard), 'r^-', label='hard error')
    ax[2].plot(eps_list, 100 * np.array(soft), 'gs-', label='error with mixed class')
    ax[2].plot(eps_list, 100 * np.array(mixed), 'k.--', label='abstention (mixed)')
    ax[2].set_xlabel(r'$\epsilon$'); ax[2].set_ylabel('%')
    ax[2].set_title('(c) abstention absorbs ambiguity'); ax[2].legend()
    for eps, c in zip(eps_list, ['tab:green', 'tab:olive', 'tab:orange',
                                 'tab:red', 'tab:purple']):
        fpr, tpr = rocs[eps]
        ax[3].plot(fpr, tpr, '-', color=c,
                   label=r'$\epsilon=%.2f$, AUROC=%.2f' % (eps, aurocs[eps_list.index(eps)]))
    ax[3].plot([0, 1], [0, 1], 'k:', lw=1)
    ax[3].set_xlabel('false positive rate'); ax[3].set_ylabel('true positive rate')
    ax[3].set_title('(d) wave-vs-vortex ROC'); ax[3].legend(fontsize=7.5)
    plt.tight_layout(); _save('fig5_degradation.png'); _dump()


# ======================================================================
# Figure 6 — Kelvin-Helmholtz DNS: generation rate, pairing event, baselines
# ======================================================================
def fig6():
    print('[fig6] KH DNS (~75 s)')
    from scipy import ndimage
    t0 = time.time()
    N, nu, dt, t_end = 256, 2e-4, 0.01, 60.0
    sim = Spectral2D(N, nu)
    L = 2 * np.pi
    xz = np.linspace(0, L, N, endpoint=False)
    Xg, Zg = np.meshgrid(xz, xz, indexing='xy')
    delta = 0.4446 / 2.0
    z1, z2 = np.pi / 2, 3 * np.pi / 2
    U0 = 1.0
    Ub = U0 * (np.tanh((Zg - z1) / delta) - np.tanh((Zg - z2) / delta) - 1.0)
    om = -(U0 / delta) * (np.cosh((Zg - z1) / delta) ** -2 -
                          np.cosh((Zg - z2) / delta) ** -2)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((N, N))
    nh = np.fft.rfft2(noise)
    nh *= (sim.K2 <= 64) & (sim.K2 > 0)
    noise = np.fft.irfft2(nh)
    om = om + 1e-3 * noise / np.std(noise)
    wh = np.fft.rfft2(om)

    sigma_theory = 0.1897 * U0 / delta
    n_steps = int(t_end / dt)
    diag = int(0.5 / dt)
    times, E1, E2, kpk, nvort, snaps = [], [], [], [], [], []
    snap_times, si = [14, 26, 40, 56], 0
    field_store = []                        # for windowed DMD
    for step in range(n_steps + 1):
        t = step * dt
        if step % diag == 0:
            w = np.fft.irfft2(wh)
            field_store.append(w.astype(np.float32))
            Fx = np.fft.rfft(w, axis=1)
            Ek = np.sum(np.abs(Fx) ** 2, axis=0)
            times.append(t); E1.append(Ek[1]); E2.append(Ek[2])
            u, v, _ = sim.velocity(wh)
            Fu = np.fft.rfft(u - Ub, axis=1); Fv = np.fft.rfft(v, axis=1)
            spec = np.sum(np.abs(Fu) ** 2 + np.abs(Fv) ** 2, axis=0)
            kpk.append(int(np.argmax(spec[1:9])) + 1)
            band = (Zg > z1 - 5 * delta) & (Zg < z1 + 5 * delta)
            wb = np.where(band, w, 0.0)
            mask = wb < 0.45 * wb.min()
            lab, nc = ndimage.label(mask)
            left, right = lab[:, 0], lab[:, -1]
            pairs = set((l, r) for l, r in zip(left, right)
                        if l > 0 and r > 0 and l != r)
            if nc:
                sizes = ndimage.sum(mask, lab, index=range(1, nc + 1))
                bigset = {i + 1 for i, s in enumerate(sizes)
                          if s >= 0.25 * sizes.max()}
                pairs_big = {(l, r) for (l, r) in pairs
                             if l in bigset and r in bigset}
                nvort.append(max(0, len(bigset) - len(pairs_big)))
            else:
                nvort.append(0)
            if si < len(snap_times) and abs(t - snap_times[si]) < dt / 2:
                snaps.append((t, w.copy())); si += 1
        if step < n_steps:
            wh = sim.step_rk4(wh, dt)
    print('   DNS %.0f s' % (time.time() - t0))

    times = np.array(times); E1a = np.array(E1); E2a = np.array(E2)
    kpk = np.array(kpk); nvort = np.array(nvort)
    Emax = E2a.max()
    selfit = (E2a > 1e-7 * Emax) & (E2a < 1e-3 * Emax) & (times > 1.0)
    p = np.polyfit(times[selfit], np.log(E2a[selfit]), 1)
    sigma_fit = p[0] / 2.0
    err_pct = 100 * (sigma_fit - sigma_theory) / sigma_theory
    i_sat = int(np.argmax(E2a)); t_sat = float(times[i_sat])
    # event time 1: SEFT spectral-peak shift (sustained k_peak = 1)
    t_seft = None
    for i in range(i_sat, len(times) - 2):
        if kpk[i] == 1 and kpk[i + 1] == 1 and kpk[i + 2] == 1:
            t_seft = float(times[i]); break
    # event time 2: ground truth from vortex-core count (sustained 1)
    t_core = None
    for i in range(i_sat, len(times) - 2):
        if nvort[i] == 1 and nvort[i + 1] == 1 and nvort[i + 2] == 1:
            t_core = float(times[i]); break
    # baseline A: Fourier mode-energy crossover E1 > E2 sustained
    t_cross = None
    for i in range(i_sat, len(times) - 2):
        if E1a[i] > E2a[i] and E1a[i + 1] > E2a[i + 1] and E1a[i + 2] > E2a[i + 2]:
            t_cross = float(times[i]); break
    # baseline B: windowed DMD — leading-mode wavenumber content ratio
    win, stride = 12, 2
    tw, ratio = [], []
    F = np.stack([f.ravel() for f in field_store], axis=1)   # (N^2, n_snap)
    for s0 in range(0, F.shape[1] - win, stride):
        Xw = F[:, s0:s0 + win]
        X1, X2 = Xw[:, :-1], Xw[:, 1:]
        Ur, sr, Vh = np.linalg.svd(X1, full_matrices=False)
        r = 6
        Ur, sr_, Vr = Ur[:, :r], sr[:r], Vh[:r, :].conj().T
        Atil = Ur.conj().T @ X2 @ Vr / sr_
        lam, W = np.linalg.eig(Atil)
        Phi = X2 @ Vr @ (W / sr_)
        b = np.linalg.lstsq(Phi, Xw[:, 0], rcond=None)[0]
        amp = np.abs(b) * np.abs(lam) ** (win / 2)
        jlead = int(np.argmax(amp * (np.abs(np.angle(lam)) > 1e-3)))
        mode = Phi[:, jlead].reshape(N, N)
        mk = np.abs(np.fft.rfft(mode.real, axis=1)).sum(axis=0)
        ratio.append(mk[1] / max(mk[2], 1e-12))
        tw.append(times[s0 + win // 2])
    tw = np.array(tw); ratio = np.array(ratio)
    t_dmd = None
    for i in range(len(tw) - 2):
        if tw[i] > t_sat and ratio[i] > 1 and ratio[i + 1] > 1 and ratio[i + 2] > 1:
            t_dmd = float(tw[i]); break
    RESULTS['fig6'] = dict(sigma_theory=round(sigma_theory, 4),
                           sigma_fit=round(float(sigma_fit), 4),
                           err_pct=round(float(err_pct), 1),
                           t_sat=t_sat, t_core=t_core, t_seft=t_seft,
                           t_cross=t_cross, t_dmd=t_dmd,
                           Re=round(U0 * delta / nu))
    print('   sigma %.3f vs %.3f (%.1f%%); core %.1f seft %.1f cross %s dmd %s'
          % (sigma_fit, sigma_theory, err_pct, t_core, t_seft, t_cross, t_dmd))

    fig = plt.figure(figsize=(16.5, 7.4))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.55], hspace=0.34,
                          wspace=2.2)
    for i, (ts, w) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, 3 * i:3 * i + 3])
        vm = np.abs(w).max()
        ax.imshow(w, origin='lower', cmap='RdBu_r', vmin=-vm, vmax=vm,
                  extent=[0, L, 0, L])
        ax.set_ylim(z1 - 0.9, z1 + 0.9); ax.grid(False)
        ax.set_title('t = %.0f' % ts)
        if i == 0:
            ax.set_ylabel('vorticity (upper layer)')
    ax = fig.add_subplot(gs[1, 0:4])
    ax.semilogy(times, E2a / Emax, 'b-', label=r'mode $k_x{=}2$ (most unstable)')
    ax.semilogy(times, E1a / Emax, 'g-', label=r'mode $k_x{=}1$ (subharmonic)')
    tl = times[selfit]
    ax.semilogy(tl, np.exp(np.polyval(p, tl)) / Emax, 'r--', lw=2,
                label=r'fit $\sigma=%.3f$' % sigma_fit)
    ax.semilogy(tl, np.exp(2 * sigma_theory * (tl - tl[0])) * E2a[selfit][0] / Emax,
                'k:', lw=2, label=r'Michalke $\sigma^\ast=%.3f$' % sigma_theory)
    ax.set_xlabel('t'); ax.set_ylabel('normalised modal energy')
    ax.set_title('(e) linear growth: %.1f%% error' % err_pct); ax.legend()
    ax = fig.add_subplot(gs[1, 4:8])
    ax.step(times, kpk, color='purple', lw=2, where='post', label=r'$k_{\rm peak}(t)$')
    ax.step(times, nvort, color='darkorange', lw=1.6, where='post',
            label=r'core count $N_{\rm SC}(t)$')
    for tt, cc, nm in [(t_core, 'k', 'cores 2$\\to$1 (truth)'),
                       (t_seft, 'crimson', 'SEFT $k_{\\rm peak}$'),
                       (t_cross, 'green', 'energy crossover'),
                       (t_dmd, 'blue', 'windowed DMD')]:
        if tt:
            ax.axvline(tt, color=cc, ls=':', lw=1.6, label='%s: %.1f' % (nm, tt))
    ax.set_xlabel('t'); ax.set_ylim(0.4, 4.2); ax.legend(fontsize=7.5)
    ax.set_title('(f) pairing-event timing: four estimates')
    ax = fig.add_subplot(gs[1, 8:12])
    ax.plot(tw, ratio, 'b-', lw=1.8)
    ax.axhline(1, color='k', ls='--', lw=1)
    if t_dmd:
        ax.axvline(t_dmd, color='blue', ls=':', lw=1.6)
    ax.set_xlabel('t'); ax.set_ylabel(r'$|\hat{\phi}(k_x{=}1)|/|\hat{\phi}(k_x{=}2)|$')
    ax.set_title('(g) windowed-DMD leading-mode content')
    _save('fig6_kh.png'); _dump()


# ======================================================================
# Figure 7 — vortex-merger event prediction across three parameter sets
# ======================================================================
def _merger_case(a0, b0, nu, t_end, N=192, dt=0.01):
    from scipy import ndimage
    sim = Spectral2D(N, nu)
    L = 2 * np.pi
    xz = np.linspace(0, L, N, endpoint=False)
    Xg, Zg = np.meshgrid(xz, xz, indexing='xy')
    Gam = 1.0
    cx = cz = np.pi
    lamb = lambda x0, z0: Gam / (np.pi * a0 ** 2) * \
        np.exp(-((Xg - x0) ** 2 + (Zg - z0) ** 2) / a0 ** 2)
    om = lamb(cx - b0 / 2, cz) + lamb(cx + b0 / 2, cz)
    wh = np.fft.rfft2(om)
    t_pred = ((0.22 * b0) ** 2 - a0 ** 2) / (4 * nu)
    band = [((0.20 * b0) ** 2 - a0 ** 2) / (4 * nu),
            ((0.25 * b0) ** 2 - a0 ** 2) / (4 * nu)]
    n_steps = int(t_end / dt); diag = int(0.2 / dt)
    times, dsep, npk = [], [], []
    snap = None
    for step in range(n_steps + 1):
        t = step * dt
        if step % diag == 0:
            w = np.fft.irfft2(wh)
            lab, nc = ndimage.label(w > 0.5 * w.max())
            npk.append(nc)
            if nc >= 2:
                cents = ndimage.center_of_mass(w, lab, range(1, nc + 1))
                sizes = ndimage.sum(w > 0.5 * w.max(), lab, range(1, nc + 1))
                top2 = np.argsort(sizes)[-2:]
                c1 = np.array(cents[top2[0]]); c2 = np.array(cents[top2[1]])
                dsep.append(float(np.linalg.norm(c1 - c2) * L / N))
            else:
                dsep.append(0.0)
            times.append(t)
            if snap is None and t >= 0.6 * t_pred:
                snap = w.copy()
        if step < n_steps:
            wh = sim.step_rk4(wh, dt)
    times = np.array(times); dsep = np.array(dsep); npk = np.array(npk)
    t_complete = None
    for i in range(len(times)):
        if npk[i] == 1 and times[i] > 1.0:
            t_complete = float(times[i]); break
    dsm = np.convolve(dsep, np.ones(5) / 5, mode='same')
    t_onset = None
    below = (dsm < 0.95 * b0) & (dsep > 0)
    for i in range(4, len(times) - 4):
        if np.all(below[i:i + 5]) and times[i] > 1.0:
            t_onset = float(times[i]); break
    Trot = 2 * np.pi ** 2 * b0 ** 2 / Gam
    return dict(a0=a0, b0=b0, nu=nu, t_pred=t_pred, band=band,
                t_onset=t_onset, t_complete=t_complete, Trot=Trot,
                times=times, dsep=dsep)


def fig7():
    print('[fig7] merger prediction x3 (~90 s)')
    cases = [dict(a0=0.18, b0=1.2, nu=1e-3, t_end=26.0),
             dict(a0=0.15, b0=1.0, nu=1e-3, t_end=20.0),
             dict(a0=0.22, b0=1.5, nu=1.5e-3, t_end=30.0)]
    out = []
    for c in cases:
        r = _merger_case(**c)
        sk = interval_skill(r['t_onset'], r['band']) if r['t_onset'] else {}
        r.update(sk)
        out.append(r)
        print('   case a0=%.2f b0=%.1f: band [%.1f, %.1f] onset %s complete %s'
              % (r['a0'], r['b0'], r['band'][0], r['band'][1],
                 r['t_onset'], r['t_complete']))
    RESULTS['fig7'] = [
        {k: (round(v, 3) if isinstance(v, float) else v)
         for k, v in r.items() if k not in ('times', 'dsep')} for r in out]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.3))
    for ax, r, tag in zip(axes, out, 'abc'):
        at = np.sqrt(r['a0'] ** 2 + 4 * r['nu'] * r['times'])
        ax.plot(r['times'], r['dsep'], 'b-', lw=2, label='separation $d(t)$')
        ax.plot(r['times'], at / 0.22, 'g--', lw=1.8,
                label=r'threshold $a(t)/\chi_c$')
        ax.axvspan(r['band'][0], r['band'][1], color='orange', alpha=0.18,
                   label='predicted band (issued at $t{=}0$)')
        if r['t_onset']:
            ax.axvline(r['t_onset'], color='purple', ls='-.', lw=2,
                       label='observed onset %.1f' % r['t_onset'])
        if r['t_complete']:
            ax.axvline(r['t_complete'], color='r', ls=':', lw=2,
                       label='merger complete %.1f' % r['t_complete'])
        ax.set_xlabel('t'); ax.set_ylabel('length')
        ax.set_title('(%s) $a_0/b_0=%.2f$, $\\nu=%g$'
                     % (tag, r['a0'] / r['b0'], r['nu']))
        ax.legend(fontsize=7.5)
    plt.tight_layout(); _save('fig7_merger.png'); _dump()


# ======================================================================
if __name__ == '__main__':
    todo = sys.argv[1:] or ['all']
    fns = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4,
               fig5=fig5, fig6=fig6, fig7=fig7)
    if 'all' in todo:
        todo = list(fns)
    for name in todo:
        fns[name]()
    print('\nResults written to', RES_PATH)
