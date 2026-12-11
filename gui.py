#!/usr/bin/env python3
"""pyvaselli GUI: the layer table is a pyvaselli stack, "Start Fit" runs pyvaselli.autofit (the only fit routine).
Qt glue only; stack/material conversion lives in pyvaselli.gui_bridge / pyvaselli.materials, the fit in autofit."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")  # before numpy: the fit grid is elementwise, BLAS threads don't help

import html
import logging
import re
import shutil
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

from pyvaselli import autofit as pv_autofit, stack as pv_stack, materials as pv_materials, gui_bridge as pv_bridge
from pyvaselli import paths as pv_paths

logging.basicConfig(level=logging.INFO, format="%(message)s")  # e.g. which user file overrides a bundled default
from pyvaselli.io import load_dat

# Initialize the application
app: QtWidgets.QApplication = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

# Set up PyQtGraph
pg.setConfigOption("background", "w")
pg.setConfigOption("foreground", "k")
pg.setConfigOptions(antialias=True)

# Create a main window
main_window: QtWidgets.QMainWindow = QtWidgets.QMainWindow()
main_window.setWindowTitle("pyvaselli — Ellipsometry Data and Fits")
_screen = app.primaryScreen().availableGeometry()
main_window.resize(min(1280, _screen.width()), min(800, _screen.height()))  # default, capped to the screen
SETTINGS = ("pyvaselli", "gui")  # QSettings organisation/application: geometry, window size, splitter sizes

# Left: controls (scrollable, collapsible), right: plots + fit results (never collapsed)
splitter: QtWidgets.QSplitter = QtWidgets.QSplitter()
splitter.setChildrenCollapsible(True)
main_window.setCentralWidget(splitter)
central_widget: QtWidgets.QWidget = QtWidgets.QWidget()
layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
central_widget.setLayout(layout)
controls_scroll: QtWidgets.QScrollArea = QtWidgets.QScrollArea()
controls_scroll.setWidgetResizable(True)
controls_scroll.setWidget(central_widget)
splitter.addWidget(controls_scroll)
right_widget: QtWidgets.QWidget = QtWidgets.QWidget()
right_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(right_widget)
splitter.addWidget(right_widget)
splitter.setStretchFactor(0, 1)  # on shrinking, the scrollable controls give up width too, not only the plots
splitter.setStretchFactor(1, 3)
splitter.setCollapsible(0, True)
splitter.setCollapsible(1, False)
splitter.setSizes([480, 800])

# Plots: Ψ and folded Δ (data + model), χ² vs top-layer thickness from the grid scan
legend_label: QtWidgets.QLabel = QtWidgets.QLabel("")  # legend outside the plots, so it never covers data
legend_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
legend_label.setWordWrap(True)
right_layout.addWidget(legend_label)
plot_widget: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
plot_widget.setMinimumSize(400, 280)  # plots stay readable; at very small sizes collapse the controls instead
right_layout.addWidget(plot_widget, stretch=4)
plot_psi: pg.PlotItem = plot_widget.addPlot(title="Ψ (deg)")
plot_delta: pg.PlotItem = plot_widget.addPlot(title="Δ folded 0–180 (deg)")
plot_widget.nextRow()
plot_chi: pg.PlotItem = plot_widget.addPlot(title="χ²/N vs top-layer d (grid scan)",
                                            colspan=2)
plot_chi.setLogMode(y=True)
for _p in (plot_psi, plot_delta):
    _p.setLabel("bottom", "wavelength (nm)")
results_label: QtWidgets.QLabel = QtWidgets.QLabel("No fit yet.")
results_label.setWordWrap(True)
results_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
results_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
results_label.setStyleSheet("padding: 6px; background: #fafafa;")
results_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
results_scroll: QtWidgets.QScrollArea = QtWidgets.QScrollArea()  # long flag lists scroll instead of crushing plots
results_scroll.setWidgetResizable(True)
results_scroll.setWidget(results_label)
results_scroll.setMinimumHeight(70)
results_scroll.setMaximumHeight(190)
right_layout.addWidget(results_scroll, stretch=1)
plot_widget.ci.layout.setRowStretchFactor(0, 3)
plot_widget.ci.layout.setRowStretchFactor(1, 2)

# Add a button to load data
load_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Load Data File")
layout.addWidget(load_button)

# Add a label to show the loaded file (header details in the tooltip)
file_label: QtWidgets.QLabel = QtWidgets.QLabel("No file loaded")
file_label.setWordWrap(True)
layout.addWidget(file_label)

# Stack presets (stacks/*.yaml)
preset_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
preset_row.addWidget(QtWidgets.QLabel("Stack preset:"))
preset_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
preset_box.addItems(pv_stack.list_presets())
preset_row.addWidget(preset_box, stretch=1)
layout.addLayout(preset_row)
preset_buttons_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()  # own row: keeps the control column narrow
reset_preset_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Reset to preset")
preset_buttons_row.addWidget(reset_preset_button)
save_stack_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Save Stack…")
preset_buttons_row.addWidget(save_stack_button)
layout.addLayout(preset_buttons_row)

# Add layer management controls
layer_controls_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox("Layer Stack (bottom → top, drag to reorder)")
layer_controls_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
layer_controls_group.setLayout(layer_controls_layout)
layout.addWidget(layer_controls_group)

substrate_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
substrate_row.addWidget(QtWidgets.QLabel("Substrate:"))
substrate_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
substrate_row.addWidget(substrate_box, stretch=1)
substrate_row.addWidget(QtWidgets.QLabel("Ambient: air"))
layer_controls_layout.addLayout(substrate_row)

# Layer list and controls
layer_list_widget: QtWidgets.QListWidget = QtWidgets.QListWidget()
layer_list_widget.setDragDropMode(QtWidgets.QListWidget.DragDropMode.InternalMove)
layer_list_widget.setSelectionMode(QtWidgets.QListWidget.SelectionMode.SingleSelection)
layer_list_widget.setAcceptDrops(True)
layer_list_widget.setDropIndicatorShown(True)
layer_list_widget.setMaximumHeight(170)
layer_controls_layout.addWidget(layer_list_widget)

layer_controls: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
layer_controls_layout.addLayout(layer_controls)

add_layer_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Add Layer")
layer_controls.addWidget(add_layer_button)

remove_layer_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Remove Layer")
layer_controls.addWidget(remove_layer_button)

# Add layer stack visualization
stack_visualization: QtWidgets.QLabel = QtWidgets.QLabel()
stack_visualization.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
stack_visualization.setStyleSheet("font-weight: bold; padding: 10px;")
stack_visualization.setWordWrap(True)
layer_controls_layout.addWidget(stack_visualization)

# Add hint about layer order
hint_label: QtWidgets.QLabel = QtWidgets.QLabel("💡 Hint: Add layers from bottom (substrate) to top (air); the "
                                                "top layer is the thick one that is grid-scanned. Stack YAML files "
                                                "list the layers the other way round (top → bottom).")
hint_label.setStyleSheet("font-style: italic; color: #666; padding: 5px;")
hint_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
hint_label.setWordWrap(True)
layer_controls_layout.addWidget(hint_label)

# Parameter configuration panel for the selected layer (rebuilt on selection)
params_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox("Layer Parameters")
params_form: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
params_form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)  # label above field when narrow
params_group.setLayout(params_form)
layout.addWidget(params_group)


# Fit controls (one panel; everything pyvaselli-fit can do)
def _spin(value: float, lo: float, hi: float, decimals: int = 1, step: float = 1.0) -> QtWidgets.QDoubleSpinBox:
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    return box


def _hbox(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    row = QtWidgets.QHBoxLayout(w)
    row.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        row.addWidget(x if isinstance(x, QtWidgets.QWidget) else QtWidgets.QLabel(x))
    return w


fit_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox("Fit Controls")
fit_group.setToolTip("pyvaselli.autofit: grid scan of the top-layer d, then least squares from the best minima")
fit_form: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
fit_form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
fit_group.setLayout(fit_form)
layout.addWidget(fit_group)
d_min_spin = _spin(100.0, 0.0, 20000.0)
d_max_spin = _spin(6000.0, 0.0, 20000.0)
d_step_spin = _spin(1.0, 0.1, 100.0)
fit_form.addRow("Top-layer d scan (nm):", _hbox("min", d_min_spin, "max", d_max_spin))
fit_form.addRow("Scan step (nm):", d_step_spin)
n_minima_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
n_minima_spin.setRange(1, 50)
n_minima_spin.setValue(6)
n_refine_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
n_refine_spin.setRange(1, 20)
n_refine_spin.setValue(4)
fit_form.addRow("Grid minima:", _hbox("kept", n_minima_spin, "refined", n_refine_spin))
wl_min_spin = _spin(0.0, 0.0, 5000.0)
wl_max_spin = _spin(5000.0, 0.0, 5000.0)
fit_form.addRow("Wavelength range (nm):", _hbox("min", wl_min_spin, "max", wl_max_spin))
delta_mode_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
delta_mode_box.addItems(pv_autofit.DELTA_MODES)
delta_mode_box.setToolTip("folded: fit N, C (Δ only known in 0–180°); full: fit N, C, S (retarder data, Δ sign "
                          "known); auto: full if AutoRetarder=1 or Δ outside 0–180°")
fit_form.addRow("Δ mode:", delta_mode_box)
free_a_box: QtWidgets.QCheckBox = QtWidgets.QCheckBox("free PMMA index (top-layer A)")
free_a_box.setToolTip("also fit the Cauchy A of the top layer (CLI: --free n)")
fit_form.addRow(free_a_box)
cap_ox_box: QtWidgets.QCheckBox = QtWidgets.QCheckBox("cap oxidation")
cap_ox_box.setToolTip("aSi_cap.d = d_cap0 − 0.44·SiO2_top.d, SiO2_top.d free (needs layers aSi_cap and SiO2_top)")
cap0_spin = _spin(10.0, 0.0, 100.0, 2, 0.1)
fit_form.addRow(_hbox(cap_ox_box, "d_cap0 (nm)", cap0_spin))
calibrate_box: QtWidgets.QCheckBox = QtWidgets.QCheckBox("calibrate (top-layer Cauchy A, B, C free)")
calibrate_box.setToolTip("fit Cauchy A, B, C + d of the top layer, then offer to save the fitted material")
fit_form.addRow(calibrate_box)
depol_widget: QtWidgets.QWidget = QtWidgets.QWidget()
depol_form: QtWidgets.QFormLayout = QtWidgets.QFormLayout(depol_widget)
depol_form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
depol_form.setContentsMargins(0, 0, 0, 0)
fit_form.addRow(depol_widget)

# Add a button to start the fit (+ cancel and progress)
fit_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Start Fit")
fit_button.setEnabled(False)  # Disable until data is loaded
cancel_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Cancel")
cancel_button.setEnabled(False)
progress_label: QtWidgets.QLabel = QtWidgets.QLabel("")
fit_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
fit_row.addWidget(fit_button, stretch=1)
fit_row.addWidget(cancel_button)
use_fitted_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Use fitted as start")
use_fitted_button.setEnabled(False)
fit_row.addWidget(use_fitted_button)
layout.addLayout(fit_row)
progress_label.setWordWrap(True)
layout.addWidget(progress_label)  # own line: keeps the control column narrow

# Add save material button to main interface
save_material_button: QtWidgets.QPushButton = QtWidgets.QPushButton("💾 Save Current Material")
save_material_button.setToolTip("writes the selected layer's material as YAML into the user materials dir")
save_material_button.setStyleSheet("padding: 8px; font-size: 12px;")
layout.addWidget(save_material_button)

# Add save results button to main interface
save_results_button: QtWidgets.QPushButton = QtWidgets.QPushButton("💾 Save Results (JSON, PNG, txt)")
save_results_button.setStyleSheet("padding: 8px; font-size: 12px;")
save_results_button.setEnabled(False)  # Disable until fit is complete
layout.addWidget(save_results_button)
layout.addStretch()

# State. The layer table is the source of truth for the stack dict (pyvaselli.gui_bridge).
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
PARAM_LABELS = {"d": "d (nm)", "B": "B (µm²)", "C": "C (µm⁴)", "sigma_d": "σ_d (nm)", "bandwidth": "bandwidth FWHM (nm)"}
data: Optional[Any] = None  # DataFrame from pyvaselli.io.load_dat
header: Dict[str, Any] = {}
data_path: Optional[str] = None
registry: Dict[str, Dict[str, Any]] = pv_materials.load_registry()
layers: List[Dict[str, Any]] = []  # bottom (substrate) -> top (air), same order as the list widget
depol: Dict[str, Dict[str, Any]] = {}
stack_meta: Dict[str, str] = {"name": "custom", "comment": ""}
fitted: Dict[str, Dict[str, Any]] = {}  # last fit: name -> result param (free/expr only); the table keeps start values
fit_result: Optional[Dict[str, Any]] = None
fit_data: Optional[Any] = None
fit_worker: Optional["FitWorker"] = None


def set_status(msg: str) -> None:
    print(msg)
    main_window.statusBar().showMessage(msg)


def warn(title: str, msg: str) -> None:
    print(f"{title}: {msg}")
    QtWidgets.QMessageBox.warning(main_window, title, msg)


def fit_shown() -> bool:
    return bool(fit_result) and fit_result["file"] == data_path


def delta_mode() -> str:
    """Δ display mode: that of the fit of the loaded file, else the Δ-mode combo resolved for the loaded data"""
    if fit_shown():
        return fit_result["delta_mode"]
    return pv_autofit.resolve_delta_mode(delta_mode_box.currentText(), data, header) if data is not None else "folded"


def fold(delta: Any) -> Any:
    """Δ folded into 0–180° (identity for retarder-less data, which WVASE already reports there)."""
    return np.degrees(np.arccos(np.cos(np.radians(np.asarray(delta, float)))))


def set_spec(spec: Dict[str, Any], key: str, text: str) -> None:
    try:
        spec[key] = float(text)
    except ValueError:
        pass  # incomplete input while typing
    update_layer_texts()


def fit_label(fit: Optional[Dict[str, Any]]) -> QtWidgets.QLabel:
    text = "" if fit is None else f"fit: {fit['value']:.6g}" + (f"\u00a0±\u00a0{fit['err']:.2g}" if fit["err"] is not None else "")
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)  # wraps ("fit:" above the value) instead of widening the control column
    label.setMaximumWidth(label.fontMetrics().horizontalAdvance(text.removeprefix("fit: ")) + 12)
    if fit is not None:
        label.setStyleSheet("background-color: #C8E6C9; padding: 0 4px;")  # fitted value, not the start value
    return label


def param_row(spec: Dict[str, Any], fit: Optional[Dict[str, Any]] = None,
              expr: Optional[str] = None) -> QtWidgets.QWidget:
    """START value / min / max / vary editors that write straight into the parameter spec dict, then the last fit
    result (value ± error) next to them; the fit never overwrites the start values."""
    if expr:
        expr_label = QtWidgets.QLabel(f"= {expr}   (cap oxidation, read-only)")
        expr_label.setWordWrap(True)
        return _hbox(expr_label, fit_label(fit))
    w = QtWidgets.QWidget()
    row = QtWidgets.QHBoxLayout(w)
    row.setContentsMargins(0, 0, 0, 0)
    for key in ("value", "min", "max"):
        if key != "value":
            row.addWidget(QtWidgets.QLabel(f"{key}:"))
        edit = QtWidgets.QLineEdit(f"{spec[key]:.8g}")
        edit.textEdited.connect(lambda text, k=key: set_spec(spec, k, text))
        row.addWidget(edit, stretch=3 if key == "value" else 2)
    vary = QtWidgets.QCheckBox("Vary")
    vary.setChecked(spec["vary"])
    vary.toggled.connect(lambda on: spec.update(vary=on))
    row.addWidget(vary)
    row.addWidget(fit_label(fit), stretch=1)
    return w


def clear_form(form: QtWidgets.QFormLayout) -> None:
    while form.rowCount():
        form.removeRow(0)


def layer_text(layer: Dict[str, Any]) -> str:
    start, fit = layer["params"]["d"]["value"], fitted.get(f"{layer['name']}.d")
    if fit is None:
        return f"{layer['name']}: {layer['material']}, d = {start:.1f} nm"
    err = f" ± {fit['err']:.2g}" if fit["err"] is not None else ""
    return f"{layer['name']}: {layer['material']}, d = {fit['value']:.1f}{err} nm (fit; start {start:.1f})"


def update_layer_texts() -> None:
    for i, layer in enumerate(layers):
        item = layer_list_widget.item(i)
        if item is not None:
            item.setText(layer_text(layer))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, layer["name"])
    update_stack_visualization()


def selected_layer() -> Optional[Dict[str, Any]]:
    row = layer_list_widget.currentRow()
    return layers[row] if 0 <= row < len(layers) else None


def current_stack() -> Dict[str, Any]:
    """The layer table as a pyvaselli stack dict (raises ValueError for unusable layer names)."""
    return pv_bridge.stack_from_layers(layers, substrate_box.currentText(), depol, registry, **stack_meta)


def checked(box: QtWidgets.QCheckBox) -> bool:
    return box.isEnabled() and box.isChecked()


def param_options() -> Dict[str, Any]:
    return {"free_names": ["n"] if checked(free_a_box) else [], "cap_ox": checked(cap_ox_box),
            "calibrate": checked(calibrate_box), "cap0": cap0_spin.value()}


def fit_options() -> Dict[str, Any]:
    return param_options() | {
        "wlmin": wl_min_spin.value(), "wlmax": wl_max_spin.value(), "d_range": (d_min_spin.value(), d_max_spin.value()),
        "step": d_step_spin.value(), "n_minima": n_minima_spin.value(), "n_refine": n_refine_spin.value(),
        "delta_mode": delta_mode_box.currentText()}


def effective_params() -> Dict[str, Any]:
    """Parameters as the fit will see them (fit options applied); {} while the table is not a valid stack."""
    try:
        return pv_autofit.setup_params(current_stack(), registry, **param_options())
    except Exception:
        return {}


def refresh_material_boxes() -> None:
    current = substrate_box.currentText()
    substrate_box.blockSignals(True)
    substrate_box.clear()
    substrate_box.addItems(sorted(registry))
    substrate_box.setCurrentText(current)
    substrate_box.blockSignals(False)


def refresh_fit_controls() -> None:
    """Options only where the stack supports them (cap oxidation needs aSi_cap + SiO2_top, A/B/C a Cauchy top)."""
    names = {layer["name"] for layer in layers}
    has_cap = {"aSi_cap", "SiO2_top"} <= names
    cap_ox_box.setEnabled(has_cap)
    cap0_spin.setEnabled(has_cap)
    top_cauchy = bool(layers) and registry[layers[-1]["material"]]["kind"] == "cauchy"
    free_a_box.setEnabled(top_cauchy)
    calibrate_box.setEnabled(top_cauchy)
    check_layer_stack()


def update_depol_rows() -> None:
    clear_form(depol_form)
    for k in pv_bridge.DEPOL:
        depol_form.addRow(PARAM_LABELS[k] + ":", param_row(depol[k], fitted.get(k)))


def load_data(path: Optional[str] = None) -> None:
    """Load a WVASE .dat file (pyvaselli.io.load_dat; header shown in the label/tooltip)"""
    global data, header, data_path
    if not path:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            main_window,
            "Open Data File",
            "./75gperliter/",
            "Data Files (*.dat);;All Files (*)"
        )
    if not path:
        return
    try:
        data, header = load_dat(path)
    except Exception as e:
        warn("Load data", f"Could not read {path}:\n{e}")
        return
    data_path = str(path)
    angles = ", ".join(f"{a:g}°" for a in sorted(data.ang.unique()))
    retarder = ("Δ known on the full circle (AutoRetarder=1 or Δ outside 0–180°): Δ mode auto fits "
                "N, C, S = sin2Ψ·sinΔ" if pv_autofit.full_delta(data, header)
                else "AutoRetarder=0: Δ only known in 0–180°, fit in N = cos2Ψ, C = sin2Ψ·cosΔ")
    file_label.setText(f"Loaded: {data_path}\n{header.get('date', '?')} | {angles} | "
                       f"{data.wl.min():.0f}–{data.wl.max():.0f} nm | {len(data)} points | {retarder}")
    file_label.setToolTip("\n".join([header["comment"], header["original"], header["method_line"]]
                                    + [f"{k} = {v}" for k, v in header.get("method", {}).items()]))
    wl_min_spin.setValue(data.wl.min())
    wl_max_spin.setValue(data.wl.max())
    print(f"Data loaded from {data_path}")
    clear_fitted()  # the shown fit belongs to the previous file
    plot_data()
    check_layer_stack()


def plot_data() -> None:
    """Plot the data (Ψ, Δ folded 0–180 or unfolded in Δ mode full, one colour per angle)"""
    for plot in (plot_psi, plot_delta, plot_chi):
        plot.clear()
    full = delta_mode() == "full"
    plot_delta.setTitle("Δ (deg), full circle (fit in N, C, S)" if full else "Δ folded 0–180 (deg)")
    if data is None:
        legend_label.setText("")
        return
    legend = []
    for i, (angle, sub) in enumerate(data.groupby("ang")):
        c = COLORS[i % len(COLORS)]
        legend.append(f"<span style='color:{c}; font-weight:bold'>● {angle:g}°</span>")
        kw = dict(pen=None, symbol="o", symbolSize=5, symbolPen=c, symbolBrush=None, name=f"data {angle:g}°")
        plot_psi.plot(sub.wl.to_numpy(), sub.psi.to_numpy(), **kw)
        plot_delta.plot(sub.wl.to_numpy(), sub.delta.to_numpy() if full else fold(sub.delta), **kw)
    legend_label.setText(" &nbsp; ".join(legend) + " &nbsp; — circles: data, lines: model")


def plot_fit() -> None:
    """Data + model (1 nm grid, all angles) and the χ²-vs-d grid curve of the last fit"""
    plot_data()
    for i, (angle, (wl, psi, delta)) in enumerate(pv_autofit.model_curves(fit_result, fit_data).items()):
        pen = pg.mkPen(COLORS[i % len(COLORS)], width=2)
        plot_psi.plot(wl, psi, pen=pen, name=f"model {angle:g}°")
        plot_delta.plot(wl, pv_autofit.break_wraps(delta), pen=pen, name=f"model {angle:g}°", connect="finite")
    grid, top = fit_result["grid"], fit_result["top"]
    if grid:
        n = len(fit_result["components"]) * fit_result["npoints"]
        plot_chi.plot(grid["d"], np.asarray(grid["chi2"]) / n, pen=pg.mkPen("k", width=1))
        m = np.asarray(grid["minima"])
        plot_chi.plot(m[:, 0], m[:, 1] / n, pen=None, symbol="o", symbolBrush="r", symbolSize=7)
        plot_chi.addItem(pg.InfiniteLine(fit_result["params"][top]["value"], pen=pg.mkPen("r", width=1)))
        plot_chi.setLabel("bottom", f"{top} (nm)")


def show_results() -> None:
    """χ²_red, dof, flags, free parameters and candidate minima of the last fit"""
    res = fit_result
    p, top = res["params"], res["top"]
    lines = [f"<span style='font-size:15pt'><b>{top} = {p[top]['value']:.1f} ± {p[top]['err'] or 0:.2g} nm</b>"
             f" &nbsp; χ²<sub>red</sub> = {res['chi2r']:.4g} &nbsp; dof = {res['dof']}</span>"
             f" &nbsp; Δ mode {res['delta_mode']} (fit in {', '.join(res['components'])})"
             f" &nbsp; ({html.escape(Path(res['file']).name)}, stack {html.escape(res['stack']['name'])}, "
             f"{res['npoints']} points, {res['runtime_s']:.0f} s)"]
    if res["flags"]:
        lines.append("<span style='color:#c00; font-weight:bold; font-size:12pt'>FLAGS: "
                     + html.escape("; ".join(res["flags"])) + "</span>")
    else:
        lines.append("<span style='color:#080; font-weight:bold'>flags: none (no parameter at a bound or "
                     "undetermined, no ambiguous minimum)</span>")
    lines.append("Fitted: " + ", ".join(
        f"{k} = {v['value']:.6g}" + (f" ± {v['err']:.2g}" if v["err"] is not None else " (expr)")
        for k, v in p.items() if v["vary"] or v["expr"] or k in res["free"]))
    lines.append("Candidate minima: " + "; ".join(
        f"d = {c['d']:.1f} nm, χ²<sub>red</sub> {c['chi2r']:.4g} (×{c['ratio']:.1f})" for c in res["candidates"]))
    results_label.setText("<br>".join(lines))


def update_layer_list() -> None:
    """Update the layer list widget with current layers"""
    row = layer_list_widget.currentRow()
    layer_list_widget.blockSignals(True)
    layer_list_widget.clear()

    # Add layers in reverse order (from substrate to air)
    for layer in layers:
        item = QtWidgets.QListWidgetItem(layer_text(layer))
        item.setData(QtCore.Qt.ItemDataRole.UserRole, layer["name"])
        layer_list_widget.addItem(item)
    layer_list_widget.setCurrentRow(min(max(row, 0), len(layers) - 1))
    layer_list_widget.blockSignals(False)

    # Update stack visualization
    update_stack_visualization()
    refresh_fit_controls()
    on_layer_selected()


def on_layer_reordered(*_: Any) -> None:
    """Update the layers list when items are reordered via drag and drop"""
    global layers

    # The list is displayed from bottom (substrate) to top (air)\n    # But the layers list is maintained in the exact same order as the UI list\n    # to keep things consistent. So we don't reverse it anymore when rebuilding the global list.\n    \n    # Get the current order from the list widget\n    new_order = []\n    for i in range(layer_list_widget.count()):\n        item = layer_list_widget.item(i)\n        layer_text = item.text()\n        layer_id = int(layer_text.split(':')[0].split()[1])\n        \n        # Find the layer in the original layers list\n        for layer in layers:\n            if layer['id'] == layer_id:\n                new_order.append(layer)\n                break\n    \n    # Update the global layers list with the new order (do NOT reverse it anymore!)\n    layers = new_order
    by_name = {layer["name"]: layer for layer in layers}
    layers[:] = [by_name[layer_list_widget.item(i).data(QtCore.Qt.ItemDataRole.UserRole)]
                 for i in range(layer_list_widget.count())]

    print(f"Layer order updated: {[layer['name'] for layer in layers]}")
    update_stack_visualization()
    refresh_fit_controls()
    on_layer_selected()


def update_stack_visualization() -> None:
    """Update the visual representation of the layer stack"""
    if not layers:
        stack_visualization.setText(f"🟥 Substrate {substrate_box.currentText()} | Air 🟦")
        return

    # Build stack representation
    stack_parts = [f"🟥 Substrate {substrate_box.currentText()}"]

    # Add layers in reverse order (from substrate to air)
    for layer in layers:
        stack_parts.append(f"{layer['name']} ({layer['params']['d']['value']:.1f} nm)")

    stack_parts.append("Air 🟦")

    stack_visualization.setText(" | ".join(stack_parts))


def material_note(mat: Dict[str, Any]) -> str:
    kind = mat["kind"]
    if kind == "cauchy":
        return "Cauchy n = A + B/λ² + C/λ⁴ (λ in µm), k = 0"
    if kind == "rii":
        return f"tabulated: refractiveindex.info {mat['book']}/{mat['page']}"
    if kind == "emix":
        return f"ε-mix {mat['f']:g}·ε({mat['a']}) + {1 - mat['f']:g}·ε({mat['b']})"
    return "constant n + ik"


def on_layer_selected() -> None:
    """Rebuild the parameter panel for the selected layer (name, material, d and material fit parameters)"""
    clear_form(params_form)
    layer = selected_layer()
    if layer is None:
        params_group.setTitle("Layer Parameters (select a layer)")
        return
    params_group.setTitle(f"Layer Parameters: {layer['name']}")
    name_edit = QtWidgets.QLineEdit(layer["name"])
    name_edit.editingFinished.connect(lambda: rename_layer(layer, name_edit.text()))
    params_form.addRow("Name:", name_edit)
    material_box = QtWidgets.QComboBox()
    material_box.addItems(sorted(registry))
    material_box.setCurrentText(layer["material"])
    material_box.textActivated.connect(lambda m: set_layer_material(layer, m))
    params_form.addRow("Material:", material_box)
    mat = registry[layer["material"]]
    note = QtWidgets.QLabel(material_note(mat))
    note.setToolTip(mat.get("comment", ""))
    params_form.addRow("", note)
    eff = effective_params()
    for prop, spec in layer["params"].items():
        if prop == "f":
            continue  # ε-mix ratio is a material property; only d is shown for tabulated/mixed materials
        name = f"{layer['name']}.{prop}"
        params_form.addRow(PARAM_LABELS.get(prop, prop) + ":",
                           param_row(spec, fitted.get(name), eff.get(name, {}).get("expr")))


def rename_layer(layer: Dict[str, Any], new: str) -> None:
    new = new.strip()
    if new == layer["name"]:
        return
    if not re.fullmatch(r"[A-Za-z_]\w*", new) or new == "substrate" or any(L["name"] == new for L in layers):
        set_status(f"Layer name {new!r} rejected: must be a unique identifier (letters, digits, _)")
    else:
        layer["name"] = new
    QtCore.QTimer.singleShot(0, update_layer_list)  # not inside the editor's own signal


def set_layer_material(layer: Dict[str, Any], material: str) -> None:
    layer["material"] = material
    layer["params"] = pv_bridge.layer_params({"material": material, "d": layer["params"]["d"]}, registry)
    QtCore.QTimer.singleShot(0, update_layer_list)


def check_layer_stack() -> bool:
    """Check if layer stack has materials and update fit button state"""
    has_materials = len(layers) > 0
    fit_button.setEnabled(has_materials and data_path is not None and fit_worker is None)
    return has_materials


def add_layer(material_name: str = "PMMA", thickness: float = 100.0, vary: bool = True,
              name: Optional[str] = None) -> Dict[str, Any]:
    """Add a layer on top (next to air) with material ``material_name`` from the registry and return it"""
    base = name or re.sub(r"\W", "_", material_name.removesuffix(".mat")).lstrip("0123456789_") or "layer"
    name, i = base, 2
    while any(layer["name"] == name for layer in layers):
        name, i = f"{base}_{i}", i + 1
    layer = {"name": name, "material": material_name, "params": pv_bridge.layer_params(
        {"material": material_name, "d": {"value": thickness, "vary": vary}}, registry)}
    layers.append(layer)
    update_layer_list()
    layer_list_widget.setCurrentRow(len(layers) - 1)
    return layer


def remove_layer(layer_name: str) -> None:
    """Remove a layer from the system"""
    layers[:] = [layer for layer in layers if layer["name"] != layer_name]


def load_material_file(file_path: str, thickness: float = 500.0) -> Optional[Dict[str, Any]]:
    """Material file -> registry (legacy .mat converted, see materials.material_from_mat) + new top layer"""
    try:
        if file_path.endswith((".yaml", ".yml")):
            mat = pv_materials.load_material(file_path)
        else:
            mat = pv_materials.material_from_mat(file_path)
    except Exception as e:
        warn("Material file", f"Could not load {file_path}:\n{e}")
        return None
    registry[mat["name"]] = mat
    refresh_material_boxes()
    print(f"Loaded material {mat['name']}: {mat}")
    return add_layer(mat["name"], thickness)


def add_new_layer() -> None:
    """Add a new layer on top - a registry material (e.g. 'Cauchy' for a new Cauchy model) or a material file"""
    # Create a dialog to choose between loading file or using a registry material
    choice_dialog: QtWidgets.QDialog = QtWidgets.QDialog(main_window)
    choice_dialog.setWindowTitle("Add New Layer")
    choice_dialog.setModal(True)

    layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
    choice_dialog.setLayout(layout)

    # Add title
    title_label: QtWidgets.QLabel = QtWidgets.QLabel("Choose how to add the layer (it goes on top, next to air):")
    title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
    layout.addWidget(title_label)

    # Add buttons for the two options
    load_file_button: QtWidgets.QPushButton = QtWidgets.QPushButton("📄 Load from Material File (.yaml or legacy .mat)")
    load_file_button.setStyleSheet("padding: 10px; font-size: 12px;")

    create_new_button: QtWidgets.QPushButton = QtWidgets.QPushButton(
        "✨ Registry Material (choose 'Cauchy' for a new Cauchy model, edit A/B/C, then Save Material)")
    create_new_button.setStyleSheet("padding: 10px; font-size: 12px;")

    layout.addWidget(load_file_button)
    layout.addWidget(create_new_button)

    # Connect buttons to functions
    def load_from_file():
        choice_dialog.accept()
        # Create file dialog to select material file
        file_dialog: QtWidgets.QFileDialog = QtWidgets.QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            main_window,
            "Select Material File",
            str(pv_paths.save_dir("materials")),
            "Material Files (*.yaml *.mat);;All Files (*)"
        )

        if not file_path:
            print("Layer addition cancelled")
            return

    # Try to load Cauchy parameters from the file\n        try:\n            import os\n            # Clean up the name. material_name might just be the base file name.\n            material_name = os.path.basename(file_path).split('.')[0]
        load_material_file(file_path)

    def create_new_model():
        choice_dialog.accept()
        names = sorted(registry)
        material, ok = QtWidgets.QInputDialog.getItem(main_window, "Add Layer", "Material:", names,
                                                      names.index("Cauchy") if "Cauchy" in names else 0, False)
        if ok:
            add_layer(material, 100.0)

    load_file_button.clicked.connect(load_from_file)
    create_new_button.clicked.connect(create_new_model)

    # Show choice dialog
    choice_dialog.exec()


def confirm_replace(path: Path, what: str, other: Any = None) -> bool:
    """Ask before overwriting ``path`` (the old file is kept as <name>.yaml.bak, one generation) or before shadowing
    ``other`` (the same name defined elsewhere). True = go on and write."""
    if path.exists():
        msg = f"{path} already exists.\nOverwrite it? The old file is kept as {path.name}.bak."
    elif other and Path(str(other)) != path:
        msg = f"{what} is already defined in {other}.\nSave {path} anyway? It will override that definition."
    else:
        return True
    if QtWidgets.QMessageBox.question(main_window, f"Save {what}", msg) != QtWidgets.QMessageBox.StandardButton.Yes:
        set_status(f"Not saved: {path}")
        return False
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    return True


def write_material(mat: Dict[str, Any], path: Any) -> Optional[Path]:
    """Write a registry material YAML (after confirmation if it overwrites or shadows one) and refresh dropdowns"""
    path = Path(path)
    other = pv_materials.material_files().get(mat["name"]) or ("this session" if mat["name"] in registry else None)
    if not confirm_replace(path, f"material {mat['name']!r}", other):
        return None
    pv_materials.save_material(mat, path)
    registry[mat["name"]] = mat
    refresh_material_boxes()
    on_layer_selected()
    set_status(f"Material {mat['name']!r} saved to {path}")
    return path


def save_current_material(name: Optional[str] = None) -> Optional[Path]:
    """Save the selected layer's material with the table's (start) values as <user materials dir>/<name>.yaml"""
    layer = selected_layer()
    if layer is None:
        warn("No Layer Selected", "Please select a layer to save its material parameters.")
        return None
    mat = dict(registry[layer["material"]])
    mat.update({prop: spec["value"] for prop, spec in layer["params"].items() if prop != "d"})
    if name is None:
        name, ok = QtWidgets.QInputDialog.getText(main_window, "Save Material",
                                                  f"Material name (saved as {pv_paths.save_dir('materials')}"
                                                  "/<name>.yaml):",
                                                  text=f"{layer['material'].removesuffix('.mat')}_{layer['name']}")
        if not ok or not name.strip():
            return None
    name = name.strip()
    mat["comment"] = f"{mat.get('comment', '')} | saved from GUI layer {layer['name']}".strip(" |")
    return write_material(mat | {"name": name}, pv_paths.save_dir("materials") / f"{name}.yaml")


def save_fitted_material(path: Optional[str] = None) -> Optional[Path]:
    """Save the material of the last calibration fit (name = file stem), default directory: user materials dir"""
    if not fit_result or "material" not in fit_result:
        return None
    mat = fit_result["material"]
    if not path:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(main_window, "Save fitted material",
                                                        str(pv_paths.save_dir("materials") / f"{mat['name']}.yaml"),
                                                        "Material YAML (*.yaml)",
                                                        options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
    if not path:
        return None
    return write_material(mat | {"name": Path(path).stem}, path)


def load_preset(name: str) -> None:
    """Load preset <name> into the table (and the σ_d/bandwidth rows) = reset the start values. The last fit stays
    shown next to them if it is the same stack."""
    try:
        st = pv_stack.load_stack(name)
        new_layers, substrate, new_depol = pv_bridge.layers_from_stack(st, registry)
    except Exception as e:
        warn("Load stack preset", str(e))
        return
    layers[:] = new_layers
    depol.clear()
    depol.update(new_depol)
    if st.get("name", name) != stack_meta["name"]:
        clear_fitted()
    stack_meta.update(name=st.get("name", name), comment=st.get("comment", ""))
    substrate_box.setCurrentText(substrate)
    preset_box.setCurrentText(name)
    update_depol_rows()
    update_layer_list()
    layer_list_widget.setCurrentRow(len(layers) - 1)


def save_stack_preset(path: Optional[str] = None) -> Optional[str]:
    """Write the table as a stack preset YAML (default: user stacks dir) and refresh the preset list"""
    try:
        st = current_stack()
    except ValueError as e:
        warn("Save stack", str(e))
        return None
    unsaved = sorted(({L["material"] for L in st["layers"]} | {st["substrate"]}) - set(pv_materials.load_registry()))
    if unsaved:
        warn("Save stack", f"Save these materials first (Save Current Material): {', '.join(unsaved)}")
        return None
    if not path:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(main_window, "Save stack preset",
                                                        str(pv_paths.save_dir("stacks") / f"{stack_meta['name']}.yaml"),
                                                        "Stack YAML (*.yaml)",
                                                        options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
    if not path:
        return None
    if not confirm_replace(Path(path), f"stack {Path(path).stem!r}", pv_stack.stack_files().get(Path(path).stem)):
        return None
    st["name"] = stack_meta["name"] = Path(path).stem
    pv_bridge.save_stack(st, path)
    preset_box.clear()
    preset_box.addItems(pv_stack.list_presets())
    preset_box.setCurrentText(st["name"])
    set_status(f"Stack saved to {path}")
    return str(path)


def clear_fitted() -> None:
    fitted.clear()
    use_fitted_button.setEnabled(False)
    update_depol_rows()
    update_layer_list()


def use_fitted_as_start() -> None:
    """Copy the last fit's values into the start values of the table (min/max/vary unchanged)"""
    named = {f"{L['name']}.{prop}": spec for L in layers for prop, spec in L["params"].items()} | depol
    for k, v in fitted.items():
        if k in named:
            named[k]["value"] = v["value"]
    update_depol_rows()
    update_layer_list()
    set_status(f"Fitted values copied to the start values: {', '.join(k for k in fitted if k in named)}")


def reset_to_preset() -> None:
    """Start values back to the selected preset"""
    if preset_box.currentText():
        load_preset(preset_box.currentText())


class FitWorker(QtCore.QThread):
    """Runs pyvaselli.autofit.run off the GUI thread; Cancel takes effect before the next stage."""
    progress = QtCore.Signal(str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, kwargs: Dict[str, Any]):
        super().__init__()
        self.kwargs, self.cancel = kwargs, False

    def run(self) -> None:
        def progress(msg: str) -> None:
            if self.cancel:
                raise pv_autofit.Cancelled()
            self.progress.emit(msg)
        try:
            self.done.emit(pv_autofit.run(progress=progress, **self.kwargs))
        except pv_autofit.Cancelled:
            self.failed.emit("cancelled")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


def start_fit() -> None:
    """Start Fit: pyvaselli.autofit on the table's stack with the fit-control options, in a worker thread"""
    global fit_worker, fit_result
    if fit_worker is not None:
        return
    if data_path is None:
        warn("Start Fit", "Load a .dat file first")
        return
    try:
        st = current_stack()
        pv_autofit.setup_params(st, registry, **param_options())  # report setup errors before the thread starts
    except Exception as e:
        warn("Start Fit", str(e))
        return
    fit_result = None
    fit_worker = FitWorker(dict(path=data_path, stack=st, registry=dict(registry), **fit_options()))
    fit_worker.progress.connect(lambda msg: progress_label.setText(f"⏳ {msg} …"))
    fit_worker.done.connect(on_fit_done)
    fit_worker.failed.connect(on_fit_failed)
    fit_button.setEnabled(False)
    cancel_button.setEnabled(True)
    progress_label.setText("⏳ starting …")
    fit_worker.start()


def cancel_fit() -> None:
    if fit_worker is not None:
        fit_worker.cancel = True
        progress_label.setText("cancelling after the current stage …")


def _fit_finished(msg: str) -> None:
    global fit_worker
    if fit_worker is not None:
        fit_worker.wait()
    fit_worker = None
    cancel_button.setEnabled(False)
    progress_label.setText(msg)
    check_layer_stack()


def on_fit_failed(msg: str) -> None:
    _fit_finished(f"fit {msg}" if msg == "cancelled" else "fit failed")
    if msg != "cancelled":
        warn("Fit failed", msg)


def on_fit_done(result: Any) -> None:
    """Show the fitted values (+ errors) next to the start values (which stay unchanged), plots, flags, candidates"""
    global fit_result, fit_data
    fit_result, fit_data = result
    _fit_finished(f"✔ fit done in {fit_result['runtime_s']:.0f} s")
    fitted.clear()
    fitted.update({k: v for k, v in fit_result["params"].items() if k in fit_result["free"] or v["expr"]})
    use_fitted_button.setEnabled(True)
    update_depol_rows()
    update_layer_list()
    plot_fit()
    show_results()
    save_results_button.setEnabled(True)
    print(pv_autofit.summary(fit_result))
    if "material" in fit_result and QtWidgets.QMessageBox.question(
            main_window, "Calibration done",
            f"Save the fitted material {fit_result['material']['name']} (A, B, C) to the user materials dir?"
            + ("\n\nFLAGS: " + "; ".join(fit_result["flags"]) if fit_result["flags"] else "")
    ) == QtWidgets.QMessageBox.StandardButton.Yes:
        save_fitted_material()


def wait_for_fit() -> None:
    """Block until the running fit has finished and its result is shown (scripts and tests)"""
    while fit_worker is not None:
        fit_worker.wait(100)
        app.processEvents()


def run_auto_fit(path: Optional[str] = None, preset: Optional[str] = None,
                 outdir: str = "results") -> Optional[Dict[str, Any]]:
    """Headless helper: load ``path`` and ``preset`` into the GUI, Start Fit, wait, save results to ``outdir``"""
    if path:
        load_data(path)
    if preset:
        load_preset(preset)
    start_fit()
    wait_for_fit()
    if fit_result is None:
        return None
    save_results(outdir)
    return fit_result


def save_results(outdir: Optional[str] = None) -> None:
    """<stem>.fit.json/.fit.png (as pyvaselli-fit, + .material.yaml for calibrations), results_<stem>.txt and
    the GUI plots as results_<stem>.png into ``outdir``"""
    if fit_result is None:
        set_status("No fit result to save")
        return
    if not outdir:
        outdir = QtWidgets.QFileDialog.getExistingDirectory(main_window, "Save results to directory", "results")
        if not outdir:
            return
    out = Path(outdir)
    try:
        summary = pv_autofit.write_outputs(fit_result, fit_data, out)
        stem = Path(fit_result["file"]).stem
        with open(out / f"results_{stem}.txt", "w") as f:
            # Write header
            f.write("=== Ellipsometry Fit Results ===\n")
            f.write(f"Date: {QtCore.QDateTime.currentDateTime().toString(QtCore.Qt.DateFormat.ISODate)}\n")
            f.write(f"File: {fit_result['file']}\n{summary}\n\n")

            # Write layer stack information
            f.write("=== Layer Stack ===\n")
            f.write(f"Substrate: {fit_result['stack']['substrate']}\n")
            for layer in reversed(fit_result["stack"]["layers"]):  # From substrate to air, fitted values
                d = fit_result["params"][f"{layer['name']}.d"]["value"]
                f.write(f"{layer['name']}: {layer['material']} - {d:.3f} nm\n")
            f.write("\n")

            # Write fit parameters
            f.write("=== Fit Parameters ===\n")
            for k, v in fit_result["params"].items():
                f.write(f"{k}: {v['value']:.6g} ± {v['err']} (vary: {v['vary']}, min: {v['min']:g}, "
                        f"max: {v['max']:g}, expr: {v['expr']})\n")
            f.write(f"chi2_red: {fit_result['chi2r']:.6g}, dof: {fit_result['dof']}\n")
            f.write(f"flags: {'; '.join(fit_result['flags']) or 'none'}\n\n")

            # Write data and fit results (model Δ folded 0-180, or full circle in Δ mode full)
            f.write("=== Data and Fit Results ===\n")
            for angle, (wl, psi, delta) in pv_autofit.model_curves(fit_result, fit_data, on_data=True).items():
                sub = fit_data[fit_data.ang == angle]
                f.write(f"\nAngle: {angle:g}°\n")
                f.write("Wavelength(nm)    Psi_Data    Psi_Fit    Delta_Data    "
                        f"Delta_Fit({fit_result['delta_mode']})\n")
                for row in zip(wl, sub.psi, psi, sub.delta, delta):
                    f.write("{:.2f}    {:.6f}    {:.6f}    {:.6f}    {:.6f}\n".format(*row))
        save_plots_as_png(out / f"results_{stem}.png")
    except Exception as e:
        warn("Save Error", f"Failed to save results: {e}")
        return
    set_status(f"Results saved to {out}/: {summary}")


def save_plots_as_png(png_path: Any) -> None:
    """Save the current plots as a single PNG file using Qt's screenshot functionality"""
    plot_widget.grab().save(str(png_path))
    print(f"Plots saved as PNG: {png_path}")


def remove_selected_layer() -> None:
    """Remove the selected layer from the system"""
    layer = selected_layer()
    if layer:
        remove_layer(layer["name"])
        update_layer_list()
        print("Layer removed successfully")


# Connect the buttons
load_button.clicked.connect(lambda: load_data())
fit_button.clicked.connect(start_fit)
cancel_button.clicked.connect(cancel_fit)
preset_box.textActivated.connect(load_preset)  # selecting the same preset again resets the start values
reset_preset_button.clicked.connect(lambda: reset_to_preset())
use_fitted_button.clicked.connect(lambda: use_fitted_as_start())
delta_mode_box.currentTextChanged.connect(lambda _: None if fit_shown() else plot_data())
save_stack_button.clicked.connect(lambda: save_stack_preset())
substrate_box.currentTextChanged.connect(lambda _: update_stack_visualization())
for _box in (free_a_box, cap_ox_box, calibrate_box):
    _box.toggled.connect(lambda _: on_layer_selected())  # cap oxidation shows its expr in the panel
cap0_spin.valueChanged.connect(lambda _: on_layer_selected())

add_layer_button.clicked.connect(add_new_layer)
remove_layer_button.clicked.connect(remove_selected_layer)
layer_list_widget.itemSelectionChanged.connect(on_layer_selected)
layer_list_widget.model().rowsMoved.connect(on_layer_reordered)
save_material_button.clicked.connect(lambda: save_current_material())
save_results_button.clicked.connect(lambda: save_results())

# Initialize materials and the layer table with the first preset
refresh_material_boxes()
if preset_box.count():
    load_preset(preset_box.currentText())


def save_settings(settings: Optional[QtCore.QSettings] = None) -> None:
    """Remember window geometry/size and the splitter position (QSettings "pyvaselli"/"gui" by default)"""
    s = settings or QtCore.QSettings(*SETTINGS)
    s.setValue("geometry", main_window.saveGeometry())
    s.setValue("size", main_window.size())
    s.setValue("splitter", splitter.saveState())
    s.sync()


def restore_settings(settings: Optional[QtCore.QSettings] = None) -> None:
    """Restore what save_settings stored; the window size is capped to the available screen"""
    s = settings or QtCore.QSettings(*SETTINGS)
    if s.value("geometry") is not None:
        main_window.restoreGeometry(s.value("geometry"))
    size = s.value("size")
    if size is not None:
        screen = app.primaryScreen().availableGeometry()
        main_window.resize(min(size.width(), screen.width()), min(size.height(), screen.height()))
    if s.value("splitter") is not None:
        splitter.restoreState(s.value("splitter"))


# Show the main window and start the Qt event loop (not on import, so the module can be tested headless)
if __name__ == "__main__":
    restore_settings()
    app.aboutToQuit.connect(save_settings)
    main_window.show()
    app.exec()
