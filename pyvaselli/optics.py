"""Vectorised characteristic-matrix (Abelès) solver for isotropic stacks with depolarisation averaging.

Sign convention: ``rcoef`` returns rp with the OPPOSITE sign to WVASE/pyElli
(r = (η0·B - C)/(η0·B + C) for both polarisations), hence ``-2X`` in ``model_NC`` and ``-rp/rs`` in ``psi_delta``. n = n' + ik (pyElli's Δ has the opposite sign of arg ρ here).
With X + iY = rp·rs* of this solver: C = sin2Ψ·cosΔ = -2X/(|rs|²+|rp|²), S = sin2Ψ·sinΔ = +2Y/(|rs|²+|rp|²) with Δ in
the WVASE/pyElli convention (checked against ``elli.Structure.evaluate`` incl. the sign of Δ, tests/test_optics.py).
"""
import numpy as np

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(9)  # Gauss-Hermite nodes for a unit Gaussian
GH_W = GH_W / GH_W.sum()
FWHM_TO_SIGMA = 1 / 2.3548


def _cos(n, s):
    return np.sqrt(1 - (s / n) ** 2 + 0j)


def _push(state, n, d, s, wl):
    """Left-multiply one layer's characteristic matrix onto (B, C) for s and p (stack built bottom-up)."""
    c = _cos(n, s)
    beta = 2 * np.pi * n * d * c / wl
    cb, sb = np.cos(beta), np.sin(beta)
    out = []
    for (B, C), eta in zip(state, (n * c, n / c)):
        out.append((cb * B - 1j * sb / eta * C, -1j * eta * sb * B + cb * C))
    return out


def _substrate(n, s):
    c = _cos(n, s)
    return [(1.0 + 0j, n * c), (1.0 + 0j, n / c)]


def _r(state, n0, s):
    c0 = _cos(n0, s)
    rs, rp = ((e0 * B - C) / (e0 * B + C) for (B, C), e0 in zip(state, (n0 * c0, n0 / c0)))
    return rp, rs


def rcoef(n_list, d_list, wl, th):
    """rp, rs of ambient / layers / substrate. n_list: complex n (ambient, layers top->bottom, substrate),
    d_list: layer thicknesses (nm); everything numpy-broadcastable with wl (nm) and th (rad)."""
    s = n_list[0] * np.sin(th)
    state = _substrate(n_list[-1], s)
    for n, d in zip(n_list[-2:0:-1], d_list[::-1]):
        state = _push(state, n, d, s, wl)
    return _r(state, n_list[0], s)


def psi_delta(rp, rs):
    """Ψ, Δ in degrees in the pyElli convention (Δ in -180..180; cosΔ, hence C, is sign-independent)."""
    rho = -rp / rs
    return np.degrees(np.arctan(np.abs(rho))), -np.degrees(np.angle(rho))


def model_NC(n_funcs, d_lower, d_top, wl, th, sig_d=0.0, bw_fwhm=0.0, chunk=2_000_000, full=False):
    """Intensity-averaged N = cos2Ψ, C = sin2Ψ·cosΔ (and S = sin2Ψ·sinΔ if ``full``) for many top-layer
    thicknesses at once.

    n_funcs : callables wl -> complex n for (ambient, top layer, lower layers..., substrate)
    d_lower : thicknesses of the layers below the top layer (nm)
    d_top   : array (G,) of top-layer thicknesses (nm), each averaged over a Gaussian of width sig_d
    wl, th  : data wavelengths (nm) and angles (rad), shape (Nd,); bw_fwhm = monochromator bandwidth (nm)
    Returns N, C (, S) of shape (Nd, G). The lower stack is computed once and reused for every d_top.
    """
    d_top = np.atleast_1d(np.asarray(d_top, float))
    wlq = wl[:, None, None] + bw_fwhm * FWHM_TO_SIGMA * GH_X[None, :, None]  # (Nd, 9, 1)
    s = np.sin(th)[:, None, None] * n_funcs[0](wlq)
    lower = _substrate(n_funcs[-1](wlq), s)
    for f, d in zip(n_funcs[-2:1:-1], d_lower[::-1]):
        lower = _push(lower, f(wlq), d, s, wlq)
    n_top, n0 = n_funcs[1](wlq), n_funcs[0](wlq)
    w = GH_W[None, :, None, None] * GH_W[None, None, None, :]
    N, C, S = (np.empty((len(wl), len(d_top))) for _ in range(3))
    step = max(1, chunk // (len(wl) * 81))
    for i in range(0, len(d_top), step):
        dg = d_top[i:i + step]
        dd = (dg[:, None] + sig_d * GH_X[None, :]).ravel()[None, None, :]  # (1, 1, g*9)
        rp, rs = _r(_push(lower, n_top, dd, s, wlq), n0, s)
        sh = (len(wl), 9, len(dg), 9)
        rp, rs = rp.reshape(sh), rs.reshape(sh)
        Ip = (w * np.abs(rp) ** 2).sum((1, 3))
        Is = (w * np.abs(rs) ** 2).sum((1, 3))
        prs = rp * np.conj(rs)
        X = (w * prs.real).sum((1, 3))
        N[:, i:i + step], C[:, i:i + step] = (Is - Ip) / (Is + Ip), -2 * X / (Is + Ip)
        if full:
            S[:, i:i + step] = 2 * (w * prs.imag).sum((1, 3)) / (Is + Ip)
    return (N, C, S) if full else (N, C)


def pseudo(N, C, S):
    """(C, S) rescaled so that N² + C² + S² = 1: what Ψ = ½·acos N, Δ = atan2(S, C) of depolarised light give back as
    sin2Ψ·cosΔ, sin2Ψ·sinΔ. Used for retarder data, whose Ψ/Δ carry no depolarisation (assumption, see README)."""
    f = np.sqrt(np.clip(1 - N ** 2, 0, None)) / np.maximum(np.hypot(C, S), 1e-12)
    return C * f, S * f
