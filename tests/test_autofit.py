import json
import os
from pathlib import Path

import numpy as np
import pytest

from pyvaselli import autofit, cli
from pyvaselli.io import load_dat
from pyvaselli.materials import load_registry, refractive_index, save_material, load_material
from pyvaselli.stack import load_stack, parameters, resolve

ROOT = Path(__file__).resolve().parents[1]
EB = ROOT / "testdata/2023_0418_pmma.dat"
CAL = ROOT / "testdata/pmma_anisol_100gl.dat"
REF = ROOT / "reference"


def test_dat_header_and_nc():
    d, head = load_dat(EB)
    assert head["auto_retarder"] is False and head["method"]["WVASE"] == "3.688"
    assert d.wl.min() == 300.0 and d.wl.max() == 1000.0 and len(d) == 213
    assert np.allclose(d.N ** 2 + d.C ** 2, 1 - (np.sin(2 * np.radians(d.psi)) * np.sin(np.radians(d.delta))) ** 2)
    assert (d.eN >= 0).all() and (d.eC > 0).all()


def test_materials(tmp_path):
    reg = load_registry()
    assert {"Si", "SiO2", "a-Si", "Cu", "Co", "Fe", "Mn", "CoFe", "IrMn", "PMMA", "Cauchy", "Constant"} <= set(reg)
    assert reg["PMMA"]["A"] == 1.479618
    wl = np.array([400.0, 800.0])
    cofe = refractive_index(reg["CoFe"], wl, reg)
    mix = np.sqrt(0.7 * refractive_index(reg["Co"], wl, reg) ** 2 + 0.3 * refractive_index(reg["Fe"], wl, reg) ** 2)
    assert np.allclose(cofe, mix)
    with pytest.raises(ValueError, match="not available"):
        refractive_index({"name": "x", "kind": "rii", "book": "Si", "page": "NoSuchPage"}, wl, reg)
    with pytest.raises(ValueError, match="outside"):
        refractive_index(reg["Si"], np.array([1500.0]), reg)
    save_material(reg["PMMA"], tmp_path / "p.yaml")
    assert load_material(tmp_path / "p.yaml") == reg["PMMA"]


def test_cap_oxidation_constraint():
    params = parameters(load_stack("pmma_on_eb_stack"), load_registry())
    autofit.cap_oxidation(params)
    assert params["SiO2_top.d"]["vary"] and not params["aSi_cap.d"]["vary"]
    assert resolve(params, {"SiO2_top.d": 9.0})["aSi_cap.d"] == pytest.approx(10 - 0.44 * 9)
    assert resolve(params, {"SiO2_top.d": 30.0})["aSi_cap.d"] == 0.0


def test_quick_calibration_narrow_grid():
    res, _ = autofit.run(CAL, "pmma_on_si", calibrate=True, d_range=(850, 900), n_refine=1)
    assert res["params"]["PMMA.d"]["value"] == pytest.approx(871.47, abs=0.1)


@pytest.mark.slow
def test_calibration_reproduces_reference(tmp_path):
    ref = json.load(open(REF / "pmma_anisol_100gl.dat.fit.json"))
    assert cli.main([str(CAL), "--stack", "pmma_on_si", "--calibrate", "--out", str(tmp_path)]) == 0
    res = json.load(open(tmp_path / "pmma_anisol_100gl.fit.json"))
    p = res["params"]
    assert p["PMMA.d"]["value"] == pytest.approx(871.5, abs=1)
    assert p["PMMA.A"]["value"] == pytest.approx(1.4796, abs=5e-4)
    assert res["chi2r"] == pytest.approx(ref["chi2r"], rel=0.2)
    mat = load_material(tmp_path / "pmma_anisol_100gl.material.yaml")
    assert mat["kind"] == "cauchy" and mat["A"] == pytest.approx(ref["x"][0], abs=5e-4)
    assert (tmp_path / "pmma_anisol_100gl.fit.png").stat().st_size > 10_000


@pytest.mark.slow
def test_eb_variant_a():
    """Reference variant 'a' (no top oxide): 3352.7 nm, second minimum >= 10x worse."""
    res, _ = autofit.run(EB, "pmma_on_eb_stack")
    p = res["params"]
    assert p["PMMA.d"]["value"] == pytest.approx(3352.7, abs=2)
    assert p["sigma_d"]["value"] == pytest.approx(18.8, abs=1)
    assert p["bandwidth"]["value"] == pytest.approx(3.3, abs=0.5)
    assert p["aSi_cap.d"]["value"] == pytest.approx(5.9, abs=0.2)
    assert res["chi2r"] == pytest.approx(45.9, rel=0.05)
    assert res["candidates"][1]["ratio"] >= 10
    assert not res["flags"]


@pytest.mark.slow
def test_eb_top_oxide_free():
    res, _ = autofit.run(EB, "pmma_on_eb_stack", free_names=["SiO2_top.d"], d_range=(1000, 6000))
    p = res["params"]["SiO2_top.d"]
    assert res["params"]["PMMA.d"]["value"] == pytest.approx(3352.7, abs=2)
    assert p["at_bound"] == "min" or p["undetermined"]
    assert any(f.startswith("SiO2_top.d") for f in res["flags"])


@pytest.mark.slow
def test_eb_cap_oxidation():
    res, _ = autofit.run(EB, "pmma_on_eb_stack", cap_ox=True, d_range=(1000, 6000))
    p = res["params"]
    assert p["PMMA.d"]["value"] == pytest.approx(3343.7, abs=3)
    assert p["SiO2_top.d"]["value"] == pytest.approx(9.2, abs=0.3)
    assert p["aSi_cap.d"]["value"] == pytest.approx(10 - 0.44 * p["SiO2_top.d"]["value"])


@pytest.mark.slow
def test_gui_auto_fit_headless(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtGui", reason="Qt GUI libraries (libGL/libEGL/libxkbcommon) not available",
                        exc_type=ImportError)
    pytest.importorskip("plotly", reason="gui.py imports elli.fitting, which needs pyElli[fitting] (plotly)")
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    import gui
    res = gui.run_auto_fit(str(EB), "pmma_on_eb_stack")
    assert res["params"]["PMMA.d"]["value"] == pytest.approx(3352.7, abs=2)
    assert (tmp_path / "results/2023_0418_pmma.fit.png").exists()
    assert not gui.main_window.isVisible()
