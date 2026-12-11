"""Layer stacks and their fit parameters, defined in YAML (``stacks/*.yaml`` in the search path of
``pyvaselli.paths``; a preset name is the file stem).

A stack is a plain dict: ``name``, ``comment``, ``ambient`` (real n, default 1), ``substrate`` (material name),
``layers`` (top -> bottom, each ``name``, ``material``, ``d`` and optional material-parameter overrides) and
``depol`` (``sigma_d``: Gaussian thickness non-uniformity of the TOP layer, ``bandwidth``: monochromator FWHM).

Parameter specs: a number (fixed) or ``{value, min, max, vary, expr, scale}``; missing min/max/scale use the
physical defaults below, ``vary`` defaults to false, ``expr`` (e.g. ``max(10 - 0.44*SiO2_top.d, 0)``) makes the
parameter a function of others. Parameter names are ``<layer>.<prop>``, ``substrate.<prop>``, ``sigma_d``,
``bandwidth``.
"""
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from . import paths
from .materials import PARAMS, refractive_index

BOUNDS = {"d": (0.0, 20000.0), "sigma_d": (0.0, 500.0), "bandwidth": (0.0, 30.0), "A": (1.0, 3.0),
          "B": (-0.1, 0.5), "C": (-0.05, 0.05), "n": (1.0, 6.0), "k": (0.0, 10.0), "f": (0.0, 1.0)}
SCALE = {"d": 1.0, "sigma_d": 1.0, "bandwidth": 1.0, "A": 0.01, "B": 1e-3, "C": 1e-4, "n": 0.01, "k": 0.01,
         "f": 0.01}


def stack_file(name_or_path):
    """Path of a preset (name in the search path) or of a stack YAML file."""
    p = Path(name_or_path)
    if not p.suffix:
        p = stack_files().get(str(name_or_path), p)
    if not p.exists():
        raise FileNotFoundError(f"stack {name_or_path!r} not found (presets: {', '.join(list_presets())})")
    return p


def load_stack(name_or_path):
    """Preset name or path to a stack YAML file."""
    with open(stack_file(name_or_path)) as f:
        return yaml.safe_load(f)


def stack_files():
    """{preset name: path} for the search path (user dirs override the bundled presets)."""
    return paths.find("stacks", lambda p: p.stem)


def list_presets():
    return sorted(stack_files())


def _param(spec, prop, default):
    spec = {"value": spec} if isinstance(spec, (int, float)) else dict(spec or {})
    lo, hi = BOUNDS[prop]
    p = {"value": float(spec.get("value", default)), "min": float(spec.get("min", lo)),
         "max": float(spec.get("max", hi)), "vary": bool(spec.get("vary", False)),
         "expr": spec.get("expr"), "scale": float(spec.get("scale", SCALE[prop]))}
    if not p["min"] <= p["value"] <= p["max"] and not p["expr"]:
        raise ValueError(f"{prop}: start value {p['value']} outside [{p['min']}, {p['max']}]")
    return p


def _material(registry, name):
    if name not in registry:
        raise KeyError(f"material {name!r} not in registry ({', '.join(sorted(registry))})")
    return registry[name]


def _layers(stack):
    return stack["layers"] + [{"name": "substrate", "material": stack["substrate"]}]


def parameters(stack, registry):
    """Ordered dict name -> parameter dict for every stack parameter."""
    params = {}
    for L in _layers(stack):
        mat = _material(registry, L["material"])
        if L["name"] != "substrate":
            params[f"{L['name']}.d"] = _param(L["d"], "d", 0.0)
        for prop in PARAMS[mat["kind"]]:
            params[f"{L['name']}.{prop}"] = _param(L.get(prop), prop, mat[prop])
    depol = stack.get("depol", {})
    params["sigma_d"] = _param(depol.get("sigma_d"), "sigma_d", 0.0)
    params["bandwidth"] = _param(depol.get("bandwidth"), "bandwidth", 0.0)
    return params


def resolve(params, values=None):
    """All parameter values: ``values`` (name -> value) over start values, then ``expr`` parameters evaluated."""
    vals = {k: p["value"] for k, p in params.items()} | (values or {})
    ns = {}
    for k, v in vals.items():
        layer, _, prop = k.rpartition(".")
        if layer:
            ns.setdefault(layer, SimpleNamespace()).__dict__[prop] = v
    for k, p in params.items():
        if p["expr"]:
            # trusted input: the user's own stack file
            vals[k] = float(eval(p["expr"], {"__builtins__": {}, "max": max, "min": min, "abs": abs}, ns))
    return vals


def optical_model(stack, registry, vals):
    """(n_funcs, d_lower, d_top) for ``optics.model_NC`` from resolved parameter values."""
    amb = float(stack.get("ambient", 1.0))
    funcs = [lambda w: np.full(np.shape(w), amb + 0j)]
    for L in _layers(stack):
        mat = _material(registry, L["material"])
        ov = {prop: vals[f"{L['name']}.{prop}"] for prop in PARAMS[mat["kind"]]}
        funcs.append(partial(refractive_index, mat, registry=registry, **ov))
    d = [vals[f"{L['name']}.d"] for L in stack["layers"]]
    return funcs, d[1:], d[0]
