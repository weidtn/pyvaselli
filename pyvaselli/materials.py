"""Named, reusable optical materials stored as small YAML files in ``materials/``.

A material is a plain dict with ``name``, ``kind``, ``comment`` and kind-specific fields:

- ``rii``      : ``book``, ``page`` from the refractiveindex.info DB bundled with pyElli
- ``cauchy``   : ``A``, ``B`` [µm²], ``C`` [µm⁴]; n = A + B/λ² + C/λ⁴ (λ in µm), k = 0
- ``constant`` : ``n``, ``k``
- ``emix``     : ``a``, ``b`` (names of other materials), ``f``; ε = f·ε_a + (1-f)·ε_b

Numeric fields (A, B, C, n, k, f) are fit parameters (see ``PARAMS``).
"""
from functools import cache
from pathlib import Path

import numpy as np
import yaml

MATERIALS_DIR = Path(__file__).resolve().parents[1] / "materials"  # shortcut: repo dir, needs an editable install
RII_GRID = np.linspace(250, 1100, 851)  # nm, tabulated materials are interpolated on this grid
PARAMS = {"cauchy": ("A", "B", "C"), "constant": ("n", "k"), "emix": ("f",), "rii": ()}


@cache
def _db():
    import elli
    return elli.db.RII()


@cache
def _rii_table(book, page):
    try:
        mat = _db().get_mat(book, page)
    except Exception as e:  # missing entry must fail loudly, never fall back
        raise ValueError(f"refractiveindex.info entry {book}/{page} not available in pyElli DB: {e}") from e
    return mat.get_refractive_index(RII_GRID)[:, 0, 0]


def refractive_index(mat, wl, registry, **override):
    """Complex n of material dict ``mat`` at wavelengths ``wl`` (nm, any shape)."""
    p = {k: mat[k] for k in PARAMS[mat["kind"]]} | override
    kind = mat["kind"]
    if kind == "cauchy":
        u = np.asarray(wl) / 1000.0
        return (p["A"] + p["B"] / u**2 + p["C"] / u**4) + 0j
    if kind == "constant":
        return np.full(np.shape(wl), p["n"] + 1j * p["k"])
    if kind == "emix":
        ea = refractive_index(registry[mat["a"]], wl, registry) ** 2
        eb = refractive_index(registry[mat["b"]], wl, registry) ** 2
        return np.sqrt(p["f"] * ea + (1 - p["f"]) * eb)
    if kind == "rii":
        wl = np.asarray(wl)
        # shortcut: 40 nm margin for the bandwidth quadrature nodes (±4.5σ of ≤20 nm FWHM), held at the edge value
        if wl.min() < RII_GRID[0] - 40 or wl.max() > RII_GRID[-1] + 40:
            raise ValueError(f"{mat['name']}: wavelengths {wl.min():.0f}-{wl.max():.0f} nm outside "
                             f"tabulated range {RII_GRID[0]:.0f}-{RII_GRID[-1]:.0f} nm (use --wlmin/--wlmax)")
        n = _rii_table(mat["book"], mat["page"])
        return np.interp(wl, RII_GRID, n.real) + 1j * np.interp(wl, RII_GRID, n.imag)
    raise ValueError(f"unknown material kind {kind!r} in {mat['name']}")


def load_material(path):
    with open(path) as f:
        mat = yaml.safe_load(f)
    if mat.get("kind") not in PARAMS:
        raise ValueError(f"{path}: unknown or missing material kind {mat.get('kind')!r}")
    return mat


def save_material(mat, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(mat, f, sort_keys=False, allow_unicode=True)


def load_registry(directory=MATERIALS_DIR):
    """All ``*.yaml`` materials in ``directory`` keyed by their ``name``."""
    return {m["name"]: m for m in map(load_material, sorted(Path(directory).glob("*.yaml")))}
