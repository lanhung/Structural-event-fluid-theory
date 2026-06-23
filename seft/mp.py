"""seft.mp — Gabor matching pursuit: SC extraction and phase-preserving
reconstruction on 2-D fields (space-space or space-time)."""
import numpy as np


def mp_gabor(field, M, sigmas=(8.0, 12.0, 16.0, 22.0)):
    """Greedy matching pursuit with real Gabor atoms.

    At each iteration: (1) locate the dominant (k1, k2) Fourier component of
    the residual; (2) band-pass around it and take the analytic envelope to
    find the atom centre and carrier phase (the phase comes from the complex
    coefficient, never from the power spectrum); (3) select the envelope
    scale that maximises captured energy; (4) least-squares amplitude and
    subtract.

    Returns recon, atoms (list of dicts), eps_hist (relative L2 residual).
    Each atom costs 9 scalars: centre (2), wavevector (2), phase, scale,
    amplitude + 2 bookkeeping slots, matching the nine-attribute SC tuple.
    """
    N1, N2 = field.shape
    I, J = np.meshgrid(np.arange(N1), np.arange(N2), indexing='ij')
    resid = field.copy()
    norm0 = np.linalg.norm(field)
    recon = np.zeros_like(field)
    atoms, eps_hist = [], [1.0]
    f1 = 2 * np.pi * np.fft.fftfreq(N1)
    f2 = 2 * np.pi * np.fft.fftfreq(N2)
    K1, K2 = np.meshgrid(f1, f2, indexing='ij')
    for _ in range(M):
        F = np.fft.fft2(resid)
        P = np.abs(F) ** 2
        P[0, 0] = 0.0
        i, j = np.unravel_index(np.argmax(P), P.shape)
        k1, k2 = f1[i], f2[j]
        bw = max(0.06, 0.35 * np.hypot(k1, k2))
        filt = np.exp(-((K1 - k1) ** 2 + (K2 - k2) ** 2) / (2 * bw ** 2))
        anal = np.fft.ifft2(F * filt)            # complex analytic field
        i0, j0 = np.unravel_index(np.argmax(np.abs(anal)), anal.shape)
        th = float(np.angle(anal[i0, j0]))       # carrier phase = arg Z
        best = None
        for sg in sigmas:
            g = (np.exp(-((I - i0) ** 2 + (J - j0) ** 2) / (4 * sg ** 2)) *
                 np.cos(k1 * (I - i0) + k2 * (J - j0) + th))
            gg = float(np.vdot(g, g).real)
            a = float(np.vdot(g, resid).real) / gg
            cap = a * a * gg
            if best is None or cap > best[0]:
                best = (cap, a, g, sg)
        _, a, g, sg = best
        recon += a * g
        resid -= a * g
        atoms.append(dict(x0=int(i0), t0=int(j0), k1=float(k1), k2=float(k2),
                          theta=th, sigma=float(sg), amp=float(a)))
        eps_hist.append(float(np.linalg.norm(resid) / norm0))
    return recon, atoms, eps_hist


# ----------------------------------------------------------------------
# Modal baselines
# ----------------------------------------------------------------------
def pod_eps(X, Ms):
    """Optimal-per-mode POD truncation errors via SVD energy."""
    s = np.linalg.svd(X, compute_uv=False)
    e2 = s ** 2
    tot = e2.sum()
    return [float(np.sqrt(max(0.0, 1 - e2[:M].sum() / tot))) for M in Ms]


def dmd_recon_eps(X, Ms):
    """Exact DMD rank-M reconstruction error of the snapshot matrix.

    Mode amplitudes are fitted by least squares over (a subsample of) all
    snapshots rather than the initial condition only, which is the standard
    remedy against amplitude blow-up from slightly unstable eigenvalues.
    """
    X1, X2 = X[:, :-1], X[:, 1:]
    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    Nt = X.shape[1]
    t_sub = np.arange(0, Nt, max(1, Nt // 32))
    out = []
    for M in Ms:
        r = min(M, len(s))
        Ur, sr, Vr = U[:, :r], s[:r], Vh[:r, :].conj().T
        Atil = Ur.conj().T @ X2 @ Vr / sr
        lam, W = np.linalg.eig(Atil)
        Phi = X2 @ Vr @ (W / sr)
        rows = [Phi * (lam ** t)[None, :] for t in t_sub]
        A_big = np.vstack(rows)
        y = X[:, t_sub].T.reshape(-1)
        b = np.linalg.lstsq(A_big, y, rcond=None)[0]
        T = np.vander(lam, Nt, increasing=True)
        Xr = (Phi * b) @ T
        out.append(float(np.linalg.norm(X - Xr.real) / np.linalg.norm(X)))
    return out


def fourier_eps(X, Ms):
    """Best-M-coefficient 2-D Fourier truncation errors."""
    F = np.fft.fft2(X)
    mag = np.abs(F).ravel()
    order = np.argsort(mag)[::-1]
    tot = (mag ** 2).sum()
    cum = np.cumsum(mag[order] ** 2)
    return [float(np.sqrt(max(0.0, 1 - cum[min(M, len(cum)) - 1] / tot)))
            for M in Ms]
