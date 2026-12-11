"""GUI layer table <-> stack dict (the ``stacks/*.yaml`` / ``pyvaselli.stack`` format), Qt-free.

ORDER: the GUI lists layers BOTTOM (next to the substrate) -> TOP (next to air); a stack's ``layers`` are
TOP -> BOTTOM. A GUI layer is ``{"name", "material", "params": {prop: spec}}`` with full specs
``{value, min, max, vary, expr, scale}`` for ``d`` and every fit parameter of its material (Cauchy A/B/C, ...).
"""
import re

import yaml

from .materials import PARAMS
from .stack import BOUNDS, SCALE, _param

DEPOL = ("sigma_d", "bandwidth")


def layer_params(layer, registry):
    """Full specs of a stack layer: ``d`` and the material parameters (defaults from the material)."""
    mat = registry[layer["material"]]
    return {"d": _param(layer.get("d", 0.0), "d", 0.0)} | {
        prop: _param(layer.get(prop), prop, mat[prop]) for prop in PARAMS[mat["kind"]]}


def layers_from_stack(stack, registry):
    """Stack dict -> (GUI layers bottom->top, substrate name, depol specs)."""
    missing = ({L["material"] for L in stack["layers"]} | {stack["substrate"]}) - set(registry)
    if missing:
        raise KeyError(f"stack {stack.get('name')!r} needs materials not in the registry: {', '.join(missing)}")
    layers = [{"name": L["name"], "material": L["material"], "params": layer_params(L, registry)}
              for L in reversed(stack["layers"])]
    depol = stack.get("depol", {})
    return layers, stack["substrate"], {k: _param(depol.get(k), k, 0.0) for k in DEPOL}


def compact(spec, prop, default=None):
    """Spec as written in a stack file: plain number if fixed with default bounds, None if it equals ``default``."""
    lo, hi = BOUNDS[prop]
    if spec["vary"] or spec.get("expr") or (spec["min"], spec["max"]) != (lo, hi) or spec["scale"] != SCALE[prop]:
        out = {k: spec[k] for k in ("value", "min", "max", "vary")}
        if spec.get("expr"):
            out["expr"] = spec["expr"]
        if spec["scale"] != SCALE[prop]:
            out["scale"] = spec["scale"]
        return out
    return None if spec["value"] == default else spec["value"]


def stack_from_layers(layers, substrate, depol, registry, name="custom", comment="", ambient=1.0):
    """GUI layers (bottom->top) -> stack dict (layers top->bottom). Raises ValueError for unusable names."""
    if not layers:
        raise ValueError("the stack has no layers")
    names = [L["name"] for L in layers]
    for n in names:
        if not re.fullmatch(r"[A-Za-z_]\w*", n) or n == "substrate":
            raise ValueError(f"layer name {n!r} must be an identifier (letters, digits, _) and not 'substrate'")
    if len(set(names)) != len(names):
        raise ValueError(f"layer names must be unique: {names}")
    out = []
    for L in reversed(layers):
        mat = registry[L["material"]]
        entry = {"name": L["name"], "material": L["material"], "d": compact(L["params"]["d"], "d")}
        for prop in PARAMS[mat["kind"]]:
            v = compact(L["params"][prop], prop, mat[prop])
            if v is not None:
                entry[prop] = v
        out.append(entry)
    dep = {k: compact(depol[k], k, 0.0) for k in DEPOL}
    return {"name": name, "comment": comment, "ambient": ambient, "substrate": substrate, "layers": out,
            "depol": {k: v for k, v in dep.items() if v is not None}}


def save_stack(stack, path):
    with open(path, "w") as f:
        yaml.safe_dump(stack, f, sort_keys=False, allow_unicode=True)
