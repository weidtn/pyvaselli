"""Retarder data (P03 item 1): synthetic WVASE file with AutoRetarder=1, fitted in the full N, C, S triplet."""
import json
from pathlib import Path

import numpy as np
import pytest

from pyvaselli import autofit, cli
from pyvaselli.io import full_delta, load_dat
from pyvaselli.materials import load_registry
from pyvaselli.optics import model_NC, pseudo
from pyvaselli.stack import load_stack, optical_model, parameters, resolve

ROOT = Path(__file__).resolve().parents[1]
EB = ROOT / "testdata/2023_0418_pmma.dat"
TRUE = {"PMMA.d": 3352.7, "aSi_cap.d": 5.9, "sigma_d": 18.8, "bandwidth": 3.3}


def write_retarder_file(path, seed=1):
    """EB stack model with known parameters + Gaussian noise of the WVASE σ (taken from the EB file), written in the
    exact WVASE .dat format (4 header lines, Å, tabs, CRLF) with AutoRetarder=1 and Δ in -180..180."""
    data, _ = load_dat(EB)
    lines = EB.read_bytes().decode().split("\r\n")
    head = [lines[0], lines[1].replace("AutoRetarder=0", "AutoRetarder=1"), "Original[synthetic_retarder.dat]",
            lines[3]]
    st, reg = load_stack("pmma_on_eb_stack"), load_registry()
    vals = resolve(parameters(st, reg), TRUE)
    funcs, d_lower, d0 = optical_model(st, reg, vals)
    wl, th = data.wl.to_numpy(), np.radians(data.ang.to_numpy())
    N, C, S = (x[:, 0] for x in model_NC(funcs, d_lower, d0, wl, th, vals["sigma_d"], vals["bandwidth"], full=True))
    C, S = pseudo(N, C, S)
    rng = np.random.default_rng(seed)
    psi = 0.5 * np.degrees(np.arccos(N)) + rng.normal(0, data.epsi)
    delta = np.degrees(np.arctan2(S, C)) + rng.normal(0, data.edelta)
    rows = [f"{w * 10:.6f}\t{a:.6f}\t{p:.6f}\t{(d + 180) % 360 - 180:.6f}\t{ep:.6g}\t{ed:.6g}"
            for w, a, p, d, ep, ed in zip(wl, data.ang, psi, delta, data.epsi, data.edelta)]
    path.write_bytes(("\r\n".join(head + rows) + "\r\n").encode())
    return path


def test_synthetic_file_is_retarder_data(tmp_path):
    data, head = load_dat(write_retarder_file(tmp_path / "synthetic_retarder.dat"))
    assert head["auto_retarder"] and full_delta(data, head) and (data.delta < -30).any() and (data.delta > 30).any()
    assert autofit.resolve_delta_mode("auto", data, head) == "full"
    eb, eb_head = load_dat(EB)
    assert not full_delta(eb, eb_head) and autofit.resolve_delta_mode("auto", eb, eb_head) == "folded"
    with pytest.raises(ValueError):
        autofit.resolve_delta_mode("both", data, head)


@pytest.mark.slow
def test_retarder_full_fit_recovers_d_and_matches_folded(tmp_path):
    path = write_retarder_file(tmp_path / "synthetic_retarder.dat")
    kw = dict(d_range=(3000, 3700), n_refine=2)
    assert cli.main([str(path), "--stack", "pmma_on_eb_stack", "--range", "3000", "3700", "--refine", "2",
                     "--out", str(tmp_path / "out")]) == 0  # --delta-mode auto
    full = json.load(open(tmp_path / "out/synthetic_retarder.fit.json"))
    assert full["delta_mode"] == "full" and full["options"]["delta_mode"] == "auto"
    assert full["components"] == ["N", "C", "S"] and full["retarder_data"]
    assert full["params"]["PMMA.d"]["value"] == pytest.approx(TRUE["PMMA.d"], abs=1)
    assert full["chi2r"] < 2  # noise only (the 0.01 error floor makes it < 1)
    folded, _ = autofit.run(path, "pmma_on_eb_stack", delta_mode="folded", **kw)
    assert folded["delta_mode"] == "folded" and folded["components"] == ["N", "C"]
    assert folded["params"]["PMMA.d"]["value"] == pytest.approx(full["params"]["PMMA.d"]["value"], abs=1)
    # forced 'full' on retarder-less data is flagged
    res, data = autofit.run(EB, "pmma_on_eb_stack", delta_mode="full", d_range=(3300, 3400), n_refine=1)
    assert any("sign of Δ is unknown" in f for f in res["flags"])
    curves = autofit.model_curves(full, load_dat(path)[0])
    assert all(d.min() < -90 and d.max() > 90 for _, _, d in curves.values())  # Δ unfolded, -180..180 as the file
