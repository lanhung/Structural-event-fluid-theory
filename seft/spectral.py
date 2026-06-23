"""seft.spectral — pseudospectral solver and space-time spectral estimation.

Sign convention: a plane wave u = cos(k x - w t) has its (k, w) spectral peak
at positive (k, w) under the frequency mapping used in `fk_spectrum`.
"""
import numpy as np


# ----------------------------------------------------------------------
# 2-D incompressible pseudospectral solver (vorticity-streamfunction)
# ----------------------------------------------------------------------
class Spectral2D:
    """Standard 2-D vorticity equation solver on [0, 2pi)^2.

    d(omega)/dt + u . grad(omega) = nu Lap(omega)

    rfft2 storage, 2/3 dealiasing, explicit RK4.
    Array layout: field[z, x] (axis 0 = z, axis 1 = x).
    """

    def __init__(self, N, nu):
        self.N, self.nu = N, nu
        k = np.fft.fftfreq(N, 1.0 / N)
        kr = np.fft.rfftfreq(N, 1.0 / N)
        self.KZ = k[:, None]
        self.KX = kr[None, :]
        self.K2 = self.KX ** 2 + self.KZ ** 2
        self.K2inv = 1.0 / np.where(self.K2 == 0, 1, self.K2)
        kmax = N / 3.0
        self.dealias = (np.abs(self.KX) < kmax) & (np.abs(self.KZ) < kmax)

    def velocity(self, wh):
        ph = wh * self.K2inv
        ph[0, 0] = 0.0
        u = np.fft.irfft2(1j * self.KZ * ph)
        w = np.fft.irfft2(-1j * self.KX * ph)
        return u, w, ph

    def rhs(self, wh):
        u, w, _ = self.velocity(wh)
        wx = np.fft.irfft2(1j * self.KX * wh)
        wz = np.fft.irfft2(1j * self.KZ * wh)
        Nh = np.fft.rfft2(u * wx + w * wz)
        return -Nh * self.dealias - self.nu * self.K2 * wh

    def step_rk4(self, wh, dt):
        k1 = self.rhs(wh)
        k2 = self.rhs(wh + 0.5 * dt * k1)
        k3 = self.rhs(wh + 0.5 * dt * k2)
        k4 = self.rhs(wh + dt * k3)
        return wh + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


# ----------------------------------------------------------------------
# Space-time spectra
# ----------------------------------------------------------------------
def fk_spectrum(u, Lx, T):
    """Complex (k, omega) coefficients of u[x, t] over the full window.

    Returns kk (Nx,), ww (Nt,), Z (Nx, Nt) with the convention that the
    coefficient of exp(i(k x - w t)) sits at positive (k, w).
    """
    Z = np.fft.fft2(u)
    Nx, Nt = u.shape
    kk = 2 * np.pi * np.fft.fftfreq(Nx, Lx / Nx)
    ww = -2 * np.pi * np.fft.fftfreq(Nt, T / Nt)
    return kk, ww, Z


def top_peaks(P, kk, ww, n, kmin=0.05, halfwin=4):
    """Greedy detection of the n strongest peaks in the k>kmin half plane.

    Returns array of rows (k, w, power)."""
    sel = kk > kmin
    kpos, Pw = kk[sel], P[sel, :].copy()
    out = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(Pw), Pw.shape)
        out.append((kpos[i], ww[j], Pw[i, j]))
        Pw[max(0, i - halfwin):i + halfwin + 1,
           max(0, j - halfwin):j + halfwin + 1] = 0.0
    return np.array(out)
