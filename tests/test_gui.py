"""Headless GUI tests (P02): the layer table is a pyvaselli stack and Start Fit runs pyvaselli.autofit."""
import copy
import os
import sys
from pathlib import Path

import pytest

from pyvaselli.materials import load_material
from pyvaselli.stack import load_stack

ROOT = Path(__file__).resolve().parents[1]
EB = str(ROOT / "testdata/2023_0418_pmma.dat")
CAL = str(ROOT / "testdata/pmma_anisol_100gl.dat")


@pytest.fixture(scope="module")
def gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtGui", reason="Qt GUI libraries not available", exc_type=ImportError)
    sys.path.insert(0, str(ROOT))
    import gui
    with pytest.MonkeyPatch.context() as mp:
        def no_modal(*args, **kw):  # a modal box would hang the headless test
            raise AssertionError(f"unexpected message box: {args[1:]}")
        mp.setattr(gui.QtWidgets.QMessageBox, "warning", no_modal)
        mp.setattr(gui.QtWidgets.QMessageBox, "question", no_modal)
        yield gui
        for box in (gui.cap_ox_box, gui.calibrate_box, gui.free_a_box):
            box.setChecked(False)
        gui.d_min_spin.setValue(100)
        gui.d_max_spin.setValue(6000)


def fit(gui):
    gui.start_fit()
    gui.wait_for_fit()
    assert gui.fit_result is not None, gui.progress_label.text()
    return gui.fit_result


def by_name(gui, name):
    return next(L for L in gui.layers if L["name"] == name)


def test_gui_table_is_a_stack(gui, tmp_path):
    gui.load_preset("pmma_on_eb_stack")
    assert gui.current_stack() == load_stack("pmma_on_eb_stack")
    assert gui.layer_list_widget.item(0).text().startswith("SiO2_bot")  # bottom first
    assert gui.cap_ox_box.isEnabled() and gui.calibrate_box.isEnabled()
    gui.cap_ox_box.setChecked(True)
    assert gui.effective_params()["aSi_cap.d"]["expr"].startswith("max(10.0 - 0.44*SiO2_top.d")
    gui.cap_ox_box.setChecked(False)
    gui.load_preset("pmma_on_si")
    assert not gui.cap_ox_box.isEnabled()
    gui.load_material_file(str(ROOT / "materials/pmma.mat"))  # legacy .mat -> registry material + top layer
    assert gui.registry["pmma.mat"]["kind"] == "cauchy" and gui.layers[-1]["name"] == "pmma"
    assert set(gui.layers[-1]["params"]) == {"d", "A", "B", "C"}
    gui.remove_selected_layer()
    assert [L["name"] for L in gui.layers] == ["SiO2", "PMMA"]
    path = gui.save_stack_preset(str(tmp_path / "my_stack.yaml"))
    assert load_stack(path) == load_stack("pmma_on_si") | {"name": "my_stack"}
    gui.preset_box.clear()  # do not leave the tmp preset name around
    gui.preset_box.addItems(gui.pv_stack.list_presets())


def test_gui_cancel(gui):
    gui.load_data(CAL)
    gui.load_preset("pmma_on_si")
    gui.start_fit()
    gui.cancel_fit()  # stops before the next stage (here: before the grid scan)
    gui.wait_for_fit()
    assert gui.fit_result is None and gui.progress_label.text() == "fit cancelled"
    assert gui.fit_button.isEnabled() and not gui.cancel_button.isEnabled()


@pytest.mark.slow
def test_gui_eb_fit_results_and_cap_oxidation(gui, tmp_path):
    gui.load_data(EB)
    gui.load_preset("pmma_on_eb_stack")
    res = fit(gui)
    top = gui.layers[-1]  # P03: the table keeps the start values, the fit result is shown next to them
    assert top["name"] == "PMMA" and gui.fitted["PMMA.d"]["value"] == pytest.approx(3352.7, abs=2)
    assert top["params"]["d"]["value"] == 2000
    assert gui.layer_list_widget.item(len(gui.layers) - 1).text().startswith("PMMA: PMMA, d = 3352.7 ± ")
    assert "flags: none" in gui.results_label.text() and not res["flags"]
    assert "Candidate minima" in gui.results_label.text()
    for plot in (gui.plot_psi, gui.plot_delta):  # acceptance 6: model curves for all 3 angles
        names = [c.name() for c in plot.listDataItems()]
        assert {"model 65°", "model 70°", "model 75°"} <= set(names)
    assert len(gui.plot_chi.listDataItems()) == 2  # grid curve + candidate minima
    gui.save_results(str(tmp_path))
    for f in ("2023_0418_pmma.fit.json", "2023_0418_pmma.fit.png", "results_2023_0418_pmma.txt",
              "results_2023_0418_pmma.png"):
        assert (tmp_path / f).stat().st_size > 1000

    gui.load_preset("pmma_on_eb_stack")
    gui.cap_ox_box.setChecked(True)
    fit(gui)
    gui.cap_ox_box.setChecked(False)
    assert gui.fitted["PMMA.d"]["value"] == pytest.approx(3343.7, abs=3)
    assert gui.fitted["SiO2_top.d"]["value"] == pytest.approx(9.2, abs=0.3)


@pytest.mark.slow
def test_gui_calibration_and_save_material(gui, tmp_path, monkeypatch):
    target = tmp_path / "PMMA_gui_cal.yaml"
    monkeypatch.setattr(gui.QtWidgets.QMessageBox, "question",
                        lambda *a, **k: gui.QtWidgets.QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(gui.QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    gui.load_data(CAL)
    gui.load_preset("pmma_on_si")
    gui.calibrate_box.setChecked(True)
    res = fit(gui)
    gui.calibrate_box.setChecked(False)
    assert gui.fitted["PMMA.d"]["value"] == pytest.approx(871.5, abs=1)
    assert gui.fitted["PMMA.A"]["value"] == pytest.approx(1.4796, abs=5e-4)
    mat = load_material(target)  # saved through the "save fitted material?" offer
    assert mat["name"] == "PMMA_gui_cal" and mat["kind"] == "cauchy"
    assert [mat[k] for k in "ABC"] == [res["material"][k] for k in "ABC"]
    assert "PMMA_gui_cal" in gui.registry


@pytest.mark.slow
def test_gui_hand_built_stack_matches_preset(gui):
    gui.load_data(CAL)
    gui.d_min_spin.setValue(700)
    gui.d_max_spin.setValue(1000)
    gui.load_preset("pmma_on_si")
    d_preset = fit(gui)["params"]["PMMA.d"]["value"]
    gui.load_preset("pmma_on_si")  # same depol start values, then build the layers by hand
    gui.layers.clear()
    gui.update_layer_list()
    gui.substrate_box.setCurrentText("Si")
    gui.add_layer("SiO2", 2.0, vary=False)
    gui.add_layer("PMMA", 900.0)
    assert [L["name"] for L in gui.layers] == ["SiO2", "PMMA"]
    res = fit(gui)
    gui.d_min_spin.setValue(100)
    gui.d_max_spin.setValue(6000)
    assert res["params"]["PMMA.d"]["value"] == pytest.approx(d_preset, abs=0.5)
    assert res["stack"]["layers"][0]["name"] == "PMMA"  # GUI top layer = first layer of the stack


def test_gui_start_values_kept_and_use_fitted(gui):
    """P03 item 2: fits do not overwrite the start values, repeated fits agree, "Use fitted as start" copies."""
    gui.load_data(CAL)
    gui.d_min_spin.setValue(700)
    gui.d_max_spin.setValue(1000)
    gui.load_preset("pmma_on_si")
    start = copy.deepcopy((gui.layers, gui.depol))
    res1 = copy.deepcopy(fit(gui))
    assert (gui.layers, gui.depol) == start  # start values unchanged
    assert gui.layer_list_widget.item(1).text().startswith(f"PMMA: PMMA, d = {res1['params']['PMMA.d']['value']:.1f}")
    res2 = fit(gui)
    gui.d_min_spin.setValue(100)
    gui.d_max_spin.setValue(6000)
    assert {k: v["value"] for k, v in res2["params"].items()} == {k: v["value"] for k, v in res1["params"].items()}
    assert res2["chi2r"] == res1["chi2r"]
    gui.use_fitted_as_start()
    assert by_name(gui, "PMMA")["params"]["d"]["value"] == res1["params"]["PMMA.d"]["value"]
    assert gui.depol["sigma_d"]["value"] == res1["params"]["sigma_d"]["value"]
    assert by_name(gui, "SiO2")["params"]["d"]["value"] == 2.0  # fixed parameter untouched
    gui.reset_to_preset()
    assert (gui.layers, gui.depol) == start and gui.fitted  # reset: start values back, fit still shown
    by_name(gui, "PMMA")["params"]["d"]["value"] = 555.0
    gui.preset_box.textActivated.emit("pmma_on_si")  # selecting the same preset again also resets
    assert (gui.layers, gui.depol) == start


def test_gui_overwrite_with_confirmation(gui, tmp_path, monkeypatch):
    """P03 item 3: overwriting a material/stack asks first and keeps one .bak generation; saves go to the user dir."""
    monkeypatch.setenv("PYVASELLI_PATH", str(tmp_path))
    answers = []
    monkeypatch.setattr(gui.QtWidgets.QMessageBox, "question", lambda *a, **k: answers.pop(0))
    yes, no = gui.QtWidgets.QMessageBox.StandardButton.Yes, gui.QtWidgets.QMessageBox.StandardButton.No
    gui.load_preset("pmma_on_si")
    gui.layer_list_widget.setCurrentRow(1)  # PMMA
    A = by_name(gui, "PMMA")["params"]["A"]
    path = gui.save_current_material("PMMA_t")  # new file: no question
    assert path == tmp_path / "materials/PMMA_t.yaml" and load_material(path)["A"] == 1.479618
    A["value"] = 1.55
    answers[:] = [no]
    assert gui.save_current_material("PMMA_t") is None and load_material(path)["A"] == 1.479618
    answers[:] = [yes]
    assert gui.save_current_material("PMMA_t") == path and load_material(path)["A"] == 1.55
    assert load_material(str(path) + ".bak")["A"] == 1.479618 and gui.registry["PMMA_t"]["A"] == 1.55
    A["value"] = 1.56
    answers[:] = [yes]
    gui.save_current_material("PMMA_t")
    assert load_material(str(path) + ".bak")["A"] == 1.55  # one generation
    answers[:] = [no]  # same name as the bundled PMMA: asks before shadowing it
    assert gui.save_current_material("PMMA") is None and not (tmp_path / "materials/PMMA.yaml").exists()
    assert not answers and gui.registry["PMMA"]["A"] == 1.479618

    seen = {}
    monkeypatch.setattr(gui.QtWidgets.QFileDialog, "getSaveFileName",
                        lambda parent, title, default, *a, **k: (seen.setdefault("default", default), ""))
    gui.load_preset("pmma_on_eb_stack")
    answers[:] = [yes]  # the dialog opens in the user stacks dir; the name shadows the bundled preset: asks
    stack = gui.save_stack_preset()
    assert Path(seen["default"]) == tmp_path / "stacks/pmma_on_eb_stack.yaml" == Path(stack) and not answers
    assert gui.pv_stack.stack_file("pmma_on_eb_stack") == Path(stack)  # now the user override of the preset
    answers[:] = [no]
    by_name(gui, "PMMA")["params"]["d"]["value"] = 1234.0
    assert gui.save_stack_preset(stack) is None and load_stack(stack)["layers"][0]["d"]["value"] == 2000
    answers[:] = [yes]
    assert gui.save_stack_preset(stack) == stack and load_stack(stack)["layers"][0]["d"]["value"] == 1234.0
    assert load_stack(stack + ".bak")["layers"][0]["d"]["value"] == 2000 and not answers
    monkeypatch.delenv("PYVASELLI_PATH")
    gui.preset_box.clear()
    gui.preset_box.addItems(gui.pv_stack.list_presets())
    gui.load_preset("pmma_on_eb_stack")


def test_gui_retarder_full_delta(gui, tmp_path):
    """P03 item 1 in the GUI: Δ mode auto -> full for retarder data, Δ plotted unfolded, mode in the result JSON."""
    import json
    import numpy as np
    from test_retarder import write_retarder_file
    path = write_retarder_file(tmp_path / "synthetic_retarder.dat")
    gui.load_data(str(path))
    gui.load_preset("pmma_on_eb_stack")
    assert gui.delta_mode_box.currentText() == "auto" and gui.delta_mode() == "full"
    assert "full circle" in gui.plot_delta.titleLabel.text
    assert min(np.nanmin(c.yData) for c in gui.plot_delta.listDataItems()) < -90  # data not folded
    gui.delta_mode_box.setCurrentText("folded")
    assert gui.delta_mode() == "folded" and min(np.nanmin(c.yData) for c in gui.plot_delta.listDataItems()) >= 0
    gui.delta_mode_box.setCurrentText("auto")
    gui.d_min_spin.setValue(3300)
    gui.d_max_spin.setValue(3400)
    res = fit(gui)
    gui.d_min_spin.setValue(100)
    gui.d_max_spin.setValue(6000)
    assert res["delta_mode"] == "full" and res["params"]["PMMA.d"]["value"] == pytest.approx(3352.7, abs=1)
    model = [c for c in gui.plot_delta.listDataItems() if c.name().startswith("model")]
    assert len(model) == 3 and min(np.nanmin(c.yData) for c in model) < -90
    gui.save_results(str(tmp_path / "out"))
    saved = json.load(open(tmp_path / "out/synthetic_retarder.fit.json"))
    assert saved["delta_mode"] == "full" and saved["options"]["delta_mode"] == "auto"
