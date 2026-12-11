"""Named, reusable optical materials stored as small YAML files in ``materials/`` dirs of the search path
(``pyvaselli.paths``: $PYVASELLI_PATH, the user dir, the bundled defaults).

A material is a plain dict with ``name``, ``kind``, ``comment`` and kind-specific fields:

- ``rii``      : ``book``, ``page`` from the refractiveindex.info DB bundled with pyElli
- ``cauchy``   : ``A``, ``B`` [µm²], ``C`` [µm⁴]; n = A + B/λ² + C/λ⁴ (λ in µm), k = 0
- ``constant`` : ``n``, ``k``
- ``emix``     : ``a``, ``b`` (names of other materials), ``f``; ε = f·ε_a + (1-f)·ε_b

Numeric fields (A, B, C, n, k, f) are fit parameters (see ``PARAMS``).
"""
import re
from functools import cache
from pathlib import Path

import numpy as np
import yaml

from . import paths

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


def material_from_mat(path):
    """Legacy GUI ``.mat`` file -> registry material named ``<file name>`` (e.g. ``pmma.mat``).

    6 numbers ``n0, n1, n2, k0, k1, k2`` are pyElli ``Cauchy`` parameters (λ in nm: n = n0 + 100 n1/λ² + 1e7 n2/λ⁴),
    i.e. A = n0, B = n1·1e-4 µm², C = n2·1e-5 µm⁴ for k = 0; dispersion-free n0 + i k0 becomes ``constant``.
    2 numbers ``n, k`` (``*_complex.mat``) become ``constant``. Drude/Lorentz files are not supported."""
    path = Path(path)
    text = path.read_text(errors="replace")
    head = " ".join(l for l in text.splitlines() if re.match(r"#\s*(dispersion|format):", l.strip(), re.I)).lower()
    if any(w in head for w in ("drude", "lorentz", "gamma")):
        raise ValueError(f"{path.name}: Drude/Lorentz .mat files are not supported, use a registry material "
                         "(e.g. the tabulated metals, pyvaselli-fit --list-materials)")
    line = next(l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#"))
    v = [float(x) for x in line.split(",")]
    comment = f"converted from legacy {path.name}"
    base = {"name": path.name}
    if len(v) == 2:
        return base | {"kind": "constant", "n": v[0], "k": v[1], "comment": comment}
    if len(v) != 6:
        raise ValueError(f"{path.name}: expected 'n0, n1, n2, k0, k1, k2' or 'n, k', got {line.strip()!r}")
    n0, n1, n2, k0, k1, k2 = v
    if not (k0 or k1 or k2):
        return base | {"kind": "cauchy", "A": n0, "B": n1 * 1e-4, "C": n2 * 1e-5,
                       "comment": comment + " (pyElli Cauchy n0, n1, n2 -> A, B = n1*1e-4 um^2, C = n2*1e-5 um^4)"}
    if not (n1 or n2 or k1 or k2):
        return base | {"kind": "constant", "n": n0, "k": k0, "comment": comment}
    raise ValueError(f"{path.name}: dispersive absorption (k1/k2 or k with n1/n2) is not representable; "
                     "use a tabulated registry material")


def material_files():
    """{name: path} of the material YAML used for every name in the search path (see ``pyvaselli.paths``)."""
    return paths.find("materials", lambda p: load_material(p)["name"])


def load_registry(directory=None):
    """All materials keyed by their ``name``: from ``directory`` only, or from the search path (user dirs override
    the bundled defaults)."""
    if directory is not None:
        return {m["name"]: m for m in map(load_material, sorted(Path(directory).glob("*.yaml")))}
    return {name: load_material(p) for name, p in material_files().items()}
