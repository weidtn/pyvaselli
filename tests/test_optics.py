import elli
import numpy as np
import pytest

from pyvaselli.optics import model_NC, psi_delta, rcoef

DB = elli.db.RII()
WL = np.linspace(300, 1000, 36)


def _mat(book, page):
    return DB.get_mat(book, page)


@pytest.mark.parametrize("layers", [
    [(("SiO2", "Malitson"), 103.0)],
    [(("SiO2", "Malitson"), 312.0), (("Cu", "Johnson"), 10.0), (("Si", "Pierce"), 8.0)],
])
@pytest.mark.parametrize("angle", [65.0, 75.0])
def test_solver_matches_elli(layers, angle):
    sub = _mat("Si", "Green-2008")
    mats = [(_mat(*bp), d) for bp, d in layers]
    res = elli.Structure(elli.AIR, [elli.Layer(m, d) for m, d in mats], sub).evaluate(WL, angle)
    n_list = [np.ones_like(WL) + 0j] + [m.get_refractive_index(WL)[:, 0, 0] for m, _ in mats] \
        + [sub.get_refractive_index(WL)[:, 0, 0]]
    psi, delta = psi_delta(*rcoef(n_list, [d for _, d in mats], WL, np.radians(angle)))
    assert np.max(np.abs(psi - res.psi)) < 1e-6
    assert np.max(np.abs((delta - res.delta + 180) % 360 - 180)) < 1e-6


def test_model_nc_without_depolarisation_is_plain_rcoef():
    th = np.radians(np.full_like(WL, 70.0))
    n = [lambda w: np.ones_like(w) + 0j, lambda w: 1.49 + 0j * w, lambda w: 1.46 + 0j * w, lambda w: 3.9 + 0.02j + 0j * w]
    N, C = model_NC(n, [2.0], [500.0, 1500.0], WL, th)
    for g, d in enumerate([500.0, 1500.0]):
        rp, rs = rcoef([f(WL) for f in n], [d, 2.0], WL, th)
        psi, delta = np.radians(psi_delta(rp, rs))
        assert np.allclose(N[:, g], np.cos(2 * psi), atol=1e-12)
        assert np.allclose(C[:, g], np.sin(2 * psi) * np.cos(delta), atol=1e-12)


def test_full_delta_sign_matches_elli():
    """S = sin2Ψ·sinΔ from model_NC(full=True): Δ = atan2(S, C) equals elli's Δ including its sign, for an absorbing
    stack where Δ is clearly negative at some wavelengths and clearly positive at others."""
    sub, ox, cu = _mat("Si", "Green-2008"), _mat("SiO2", "Malitson"), _mat("Cu", "Johnson")
    res = elli.Structure(elli.AIR, [elli.Layer(ox, 500.0), elli.Layer(cu, 10.0)], sub).evaluate(WL, 70.0)
    ref = (res.delta + 180) % 360 - 180
    assert ref.min() < -30 and ref.max() > 30
    n = [lambda w: np.ones_like(w) + 0j] + [lambda w, m=m: m.get_refractive_index(w.ravel())[:, 0, 0].reshape(w.shape)
                                            for m in (ox, cu, sub)]
    N, C, S = (x[:, 0] for x in model_NC(n, [10.0], [500.0], WL, np.radians(np.full_like(WL, 70.0)), full=True))
    delta = np.degrees(np.arctan2(S, C))
    assert np.max(np.abs((delta - ref + 180) % 360 - 180)) < 1e-6
    assert np.max(np.abs(0.5 * np.degrees(np.arccos(N)) - res.psi)) < 1e-6
    assert np.all(np.sign(delta[np.abs(ref) > 5]) == np.sign(ref[np.abs(ref) > 5]))
