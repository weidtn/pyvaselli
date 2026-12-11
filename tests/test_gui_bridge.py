from pathlib import Path

import elli
import numpy as np
import pytest

from pyvaselli.gui_bridge import layers_from_stack, stack_from_layers
from pyvaselli.materials import load_registry, material_from_mat, refractive_index
from pyvaselli.stack import load_stack, parameters

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("preset", ["pmma_on_eb_stack", "pmma_on_si"])
def test_bridge_round_trip(preset):
    reg = load_registry()
    st = load_stack(preset)
    layers, substrate, depol = layers_from_stack(st, reg)
    assert [L["name"] for L in layers] == [L["name"] for L in reversed(st["layers"])]  # GUI: bottom -> top
    assert layers[-1]["name"] == "PMMA" and set(layers[-1]["params"]) == {"d", "A", "B", "C"}
    back = stack_from_layers(layers, substrate, depol, reg, name=st["name"], comment=st["comment"])
    assert back == st
    assert parameters(back, reg) == parameters(st, reg)


def test_bridge_rejects_bad_names():
    reg = load_registry()
    layers, substrate, depol = layers_from_stack(load_stack("pmma_on_si"), reg)
    layers[0]["name"] = "PMMA"
    with pytest.raises(ValueError, match="unique"):
        stack_from_layers(layers, substrate, depol, reg)
    layers[0]["name"] = "a.b"
    with pytest.raises(ValueError, match="identifier"):
        stack_from_layers(layers, substrate, depol, reg)


@pytest.mark.parametrize("path", ["materials/pmma.mat", "PMMA_fit.mat", "materials/cofe.mat"])
def test_mat_conversion_matches_elli(path):
    mat = material_from_mat(ROOT / path)
    line = next(l for l in (ROOT / path).read_text().splitlines() if l.strip() and not l.startswith("#"))
    vals = [float(x) for x in line.split(",")]
    ref = elli.Cauchy(*vals).get_refractive_index(np.array([633.0]))
    n = refractive_index(mat, np.array([633.0]), {})
    assert abs(n[0] - complex(np.ravel(ref)[0])) < 1e-6
    assert mat["kind"] == ("constant" if path.endswith("cofe.mat") else "cauchy")


def test_mat_drude_rejected():
    with pytest.raises(ValueError, match="Drude"):
        material_from_mat(ROOT / "materials/cofe_drude.mat")
    assert material_from_mat(ROOT / "materials/cu_complex.mat")["kind"] == "constant"
