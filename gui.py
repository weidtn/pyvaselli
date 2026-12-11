#!/usr/bin/env python3
import elli
from elli.fitting import ParamsHist, fit
import glob
import numpy as np
from lmfit import minimize, fit_report
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore, QtGui
import sys
from typing import List, Dict, Any, Optional, Tuple

# Initialize the application
app: QtWidgets.QApplication = QtWidgets.QApplication(sys.argv)

# Set up PyQtGraph
pg.setConfigOption("background", "w")
pg.setConfigOption("foreground", "k")

# Create a main window
main_window: QtWidgets.QMainWindow = QtWidgets.QMainWindow()
main_window.setWindowTitle("Ellipsometry Data and Fits")
main_window.resize(1000, 600)

# Create a central widget and layout
central_widget: QtWidgets.QWidget = QtWidgets.QWidget()
main_window.setCentralWidget(central_widget)
layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
central_widget.setLayout(layout)

# Create a plot widget
plot_widget: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
layout.addWidget(plot_widget)

# Create plots
plot_psi: pg.PlotItem = plot_widget.addPlot(title="Psi", background="w")
plot_delta: pg.PlotItem = plot_widget.addPlot(title="Delta", background="w")
plot_widget.nextRow()

# Add a button to load data
load_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Load Data File")
layout.addWidget(load_button)

# Add a button to start the fit
fit_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Start Fit")
fit_button.setEnabled(False)  # Disable until data is loaded
layout.addWidget(fit_button)

# Add a label to show the loaded file
file_label: QtWidgets.QLabel = QtWidgets.QLabel("No file loaded")
layout.addWidget(file_label)

# Add layer management controls
layer_controls_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox("Layer Stack (Drag to Reorder)")
layer_controls_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
layer_controls_group.setLayout(layer_controls_layout)
layout.addWidget(layer_controls_group)

# Layer list and controls
layer_list_widget: QtWidgets.QListWidget = QtWidgets.QListWidget()
layer_list_widget.setDragDropMode(QtWidgets.QListWidget.DragDropMode.InternalMove)
layer_list_widget.setSelectionMode(QtWidgets.QListWidget.SelectionMode.SingleSelection)
layer_list_widget.setAcceptDrops(True)
layer_list_widget.setDropIndicatorShown(True)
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
layer_controls_layout.addWidget(stack_visualization)

# Add hint about layer order
hint_label: QtWidgets.QLabel = QtWidgets.QLabel("💡 Hint: Add layers from bottom (substrate) to top (air)")
hint_label.setStyleSheet("font-style: italic; color: #666; padding: 5px;")
hint_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
layer_controls_layout.addWidget(hint_label)

# Parameter configuration panel (will be updated dynamically)
params_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox("Layer Parameters")
params_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
params_group.setLayout(params_layout)
layout.addWidget(params_group)

# Add save material button to main interface
save_material_button: QtWidgets.QPushButton = QtWidgets.QPushButton("💾 Save Current Material")
save_material_button.setStyleSheet("padding: 8px; font-size: 12px;")
layout.addWidget(save_material_button)

# Add save results button to main interface
save_results_button: QtWidgets.QPushButton = QtWidgets.QPushButton("💾 Save Results (Plots and Fits)")
save_results_button.setStyleSheet("padding: 8px; font-size: 12px;")
save_results_button.setEnabled(False)  # Disable until fit is complete
layout.addWidget(save_results_button)

# Enable antialiasing for prettier plots
pg.setConfigOptions(antialias=True)

# Set up PyQtGraph background and foreground colors
pg.setConfigOptions(background="w", foreground="k")

# Initialize data variables
data: Optional[Any] = None
phis: Optional[Any] = None
lbda: Optional[Any] = None

# Store plot curves for updating
psi_curves: List[Any] = []
delta_curves: List[Any] = []

# Initialize parameters and layers
params: ParamsHist = ParamsHist()
layers: List[Dict[str, Any]] = []  # List to store layer information

# Initialize materials globally
rii_db: elli.db.RII = elli.db.RII()
Si: Any = rii_db.get_mat("Si", "Schinke")
materials: Dict[str, Any] = {
    "SiO2": rii_db.get_mat("SiO2", "Malitson"),
    "PMMA": rii_db.get_mat("poly(methyl_methacrylate)", "Zhang-Mitsubishi"),
    "Si": Si
}

def add_layer(material_name: str = "PMMA", thickness: float = 1000, cauchy_params: Optional[Tuple[float, ...]] = None) -> Dict[str, Any]:
    """Add a new layer to the system"""
    layer_id: int = len(layers) + 1
    layer: Dict[str, Any] = {
        "id": layer_id,
        "material": material_name,
        "thickness": thickness,
        "params": {},
        "widgets": {}
    }
    
    from lmfit import Parameter
    
    # Use provided Cauchy parameters or load from materials database
    if cauchy_params:
        # Use provided parameters
        n0_val, n1_val, n2_val, k0_val, k1_val, k2_val = cauchy_params
    else:
        # Load from materials database
        if material_name in materials:
            mat = materials[material_name]
            # Try to extract Cauchy parameters or use defaults
            n0_val, n1_val, n2_val = 1.47, 47, 0  # Default PMMA-like values
            k0_val, k1_val, k2_val = 0, 0, 0  # Non-absorbing by default
        else:
            # Default values
            n0_val, n1_val, n2_val = 1.47, 47, 0
            k0_val, k1_val, k2_val = 0, 0, 0
    
    # Add Cauchy parameters for this layer
    layer["params"][f"layer{layer_id}_n0"] = Parameter(name=f"layer{layer_id}_n0", value=n0_val, min=1.2, max=1.6, vary=False)
    layer["params"][f"layer{layer_id}_n1"] = Parameter(name=f"layer{layer_id}_n1", value=n1_val, min=10, max=100, vary=False)
    layer["params"][f"layer{layer_id}_n2"] = Parameter(name=f"layer{layer_id}_n2", value=n2_val, min=-1, max=2, vary=False)
    layer["params"][f"layer{layer_id}_k0"] = Parameter(name=f"layer{layer_id}_k0", value=k0_val, min=-100, max=100, vary=False)
    layer["params"][f"layer{layer_id}_k1"] = Parameter(name=f"layer{layer_id}_k1", value=k1_val, min=-40000, max=40000, vary=False)
    layer["params"][f"layer{layer_id}_k2"] = Parameter(name=f"layer{layer_id}_k2", value=k2_val, min=-40000, max=40000, vary=False)
    layer["params"][f"layer{layer_id}_d"] = Parameter(name=f"layer{layer_id}_d", value=thickness, min=0, max=2000, vary=True)
    
    # Add parameters to the params object
    for param_name, param in layer["params"].items():
        params.add(param)
    
    layers.append(layer)
    return layer

def remove_layer(layer_id: int) -> None:
    """Remove a layer from the system"""
    global layers
    layers = [layer for layer in layers if layer["id"] != layer_id]

def load_data() -> None:
    """Load data from a file"""
    global data, phis, lbda
    file_dialog: QtWidgets.QFileDialog = QtWidgets.QFileDialog()
    file_path, _ = file_dialog.getOpenFileName(
        main_window,
        "Open Data File",
        "./75gperliter/",
        "Data Files (*.dat);;All Files (*)"
    )
    if file_path:
        data = elli.read_woollam_psi_delta(file_path).loc[:, slice(0, 1450), :]
        phis = data.index.get_level_values("Angle of Incidence").unique()
        lbda = data.index.get_level_values("Wavelength").to_numpy()
        file_label.setText(f"Loaded: {file_path}")
        fit_button.setEnabled(True)
        print(f"Data loaded from {file_path}")
        plot_data()

def model(lbda: Any, angle: Any, params: Any) -> Any:
    """Build the optical model from current layers"""
    return build_model_from_layers(lbda, angle, params).evaluate(
        lbda, angle, solver=elli.Solver2x2
    )

def angular_diff(measured: Any, computed: Any) -> Any:
    """Calculate angular difference"""
    diff = np.abs(measured - computed)
    return np.minimum(diff, 180 - diff)  # wrap to smallest interval

def fit_function(params: Any, lbda: Any, data: Any) -> Any:
    """Fit function for optimization"""
    residual = []

    for i, phi_i in enumerate(phis):
        model_result = model(lbda, phi_i, params)

        model_psi = model_result.psi[
            i * len(data.loc[phi_i, "Ψ"]) : (i + 1) * len(data.loc[phi_i, "Ψ"])
        ]
        measured_psi = data.loc[(phi_i, "Ψ")].to_numpy()

        model_delta = model_result.delta[
            i * len(data.loc[phi_i, "Δ"]) : (i + 1) * len(data.loc[phi_i, "Δ"])
        ]
        measured_delta = data.loc[(phi_i, "Δ")].to_numpy()

        resid_psi = angular_diff(measured_psi, model_psi)
        resid_delta = angular_diff(measured_delta, model_delta)

        residual.append(resid_psi)
        residual.append(resid_delta)

    return np.concatenate(residual)

# Global variables for live fit curves
live_psi_curves: List[Any] = []
live_delta_curves: List[Any] = []
fit_iteration: int = 0

def update_live_fit(params: Any) -> None:
    """Callback function to update fit curves during optimization"""
    global live_psi_curves, live_delta_curves, fit_iteration
    
    # Only update every 5 iterations to avoid performance issues
    fit_iteration += 1
    if fit_iteration % 5 != 0:
        return
    
    try:
        # Generate fits for each angle with current parameters
        fits = [
            model(lbda, phis[0], params),
            model(lbda, phis[1], params),
            model(lbda, phis[2], params)
        ]
        
        # Define colors for plotting
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        
        # Clear previous live fit curves
        for curve in live_psi_curves:
            plot_psi.removeItem(curve)
        for curve in live_delta_curves:
            plot_delta.removeItem(curve)
        live_psi_curves = []
        live_delta_curves = []
        
        # Plot live fits for psi and delta
        for i, phi in enumerate(phis):
            # Plot live fits for psi
            psi_curve = plot_psi.plot(
                data.loc[phi].index.get_level_values("Wavelength").to_numpy(),
                fits[i].psi[: len(data.loc[phi].index.get_level_values("Wavelength").to_numpy())],
                pen=pg.mkPen(colors[i], width=2, style=QtCore.Qt.PenStyle.DotLine),
                name=f"Live Fit Ψ {phi}° (Iteration {fit_iteration})",
            )
            live_psi_curves.append(psi_curve)
            
            # Plot live fits for delta
            phased_fit_delta = fits[i].delta % 360
            phased_fit_delta = np.where(phased_fit_delta > 180, phased_fit_delta - 360, phased_fit_delta)
            phased_fit_delta = np.abs(phased_fit_delta)
            delta_curve = plot_delta.plot(
                data.loc[phi].index.get_level_values("Wavelength").to_numpy(),
                phased_fit_delta[: len(data.loc[phi].index.get_level_values("Wavelength").to_numpy())],
                pen=pg.mkPen(colors[i], width=2, style=QtCore.Qt.PenStyle.DotLine),
                name=f"Live Fit Δ {phi}° (Iteration {fit_iteration})",
            )
            live_delta_curves.append(delta_curve)
        
        # Force plot update
        app.processEvents()
        
    except Exception as e:
        print(f"Error updating live fit: {e}")

def perform_fit() -> None:
    """Perform the fit with live updates"""
    global fit_iteration, live_psi_curves, live_delta_curves
    
    # Reset fit iteration counter and clear any existing live curves
    fit_iteration = 0
    for curve in live_psi_curves:
        plot_psi.removeItem(curve)
    for curve in live_delta_curves:
        plot_delta.removeItem(curve)
    live_psi_curves = []
    live_delta_curves = []
    
    print("Starting fit with live updates...")
    # Debug: Show which parameters will be varied
    print("Parameters to be varied in fit:")
    for param_name, param in params.items():
        if param.vary:
            print(f"  {param_name}: {param.value} (will vary)")
        else:
            print(f"  {param_name}: {param.value} (fixed)")
    
    # Perform fit with callback for live updates
    out = minimize(fit_function, params, args=(lbda, data), method="leastsq", 
                   iter_cb=lambda params, nfev, resid, *args, **kwargs: update_live_fit(params))
    
    print(fit_report(out))
    
    # Clear live fit curves
    for curve in live_psi_curves:
        plot_psi.removeItem(curve)
    for curve in live_delta_curves:
        plot_delta.removeItem(curve)
    live_psi_curves = []
    live_delta_curves = []
    
    # Update GUI with final fit results and change color to light green
    update_gui_with_fit_results(out.params)
    
    # Enable save results button after fit is complete
    save_results_button.setEnabled(True)
    
    # Generate final fits for each angle
    fit_1 = model(lbda, phis[0], out.params)
    fit_2 = model(lbda, phis[1], out.params)
    fit_3 = model(lbda, phis[2], out.params)
    
    # Define colors for plotting
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    
    # Clear existing fit curves
    global psi_curves, delta_curves
    for curve in psi_curves:
        plot_psi.removeItem(curve)
    for curve in delta_curves:
        plot_delta.removeItem(curve)
    psi_curves = []
    delta_curves = []
    
    # Plot the final fits for psi and delta
    fits = [fit_1, fit_2, fit_3]
    for i, phi in enumerate(phis):
        # Plot the fits for psi
        psi_curve = plot_psi.plot(
            data.loc[phi].index.get_level_values("Wavelength").to_numpy(),
            fits[i].psi[: len(data.loc[phi].index.get_level_values("Wavelength").to_numpy())],
            pen=pg.mkPen(colors[i], width=2),
            name=f"Fit Ψ {phi}°",
        )
        psi_curves.append(psi_curve)

        # Plot the fits for delta
        phased_fit_delta = fits[i].delta % 360
        phased_fit_delta = np.where(phased_fit_delta > 180, phased_fit_delta - 360, phased_fit_delta)
        phased_fit_delta = np.abs(phased_fit_delta)
        delta_curve = plot_delta.plot(
            data.loc[phi].index.get_level_values("Wavelength").to_numpy(),
            phased_fit_delta[: len(data.loc[phi].index.get_level_values("Wavelength").to_numpy())],
            pen=pg.mkPen(colors[i], width=2),
            name=f"Fit Δ {phi}°",
        )
        delta_curves.append(delta_curve)

def plot_data() -> None:
    """Plot the data"""
    if data is not None and phis is not None:
        # Define colors for plotting
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        
        plot_psi.clear()
        plot_delta.clear()
        for i, phi in enumerate(phis):
            plot_psi.plot(
                data.loc[phi].index.get_level_values("Wavelength").to_numpy(),
                data.loc[(phi, "Ψ")].to_numpy(),
                pen=None,
                symbol="o",
                symbolBrush=colors[i],
                name=f"Data Ψ {phi}°",
            )
            plot_delta.plot(
                data.loc[phi].index.get_level_values("Wavelength").to_numpy(),
                data.loc[(phi, "Δ")].to_numpy(),
                pen=None,
                symbol="o",
                symbolBrush=colors[i],
                name=f"Data Δ {phi}°",
            )

def update_layer_list() -> None:
    """Update the layer list widget with current layers"""
    layer_list_widget.clear()
    
    # Add layers in reverse order (from substrate to air)
    for layer in layers:
        layer_list_widget.addItem(f"Layer {layer['id']}: {layer['material']}")
    
    # Update stack visualization
    update_stack_visualization()

def on_layer_reordered() -> None:
    """Update the layers list when items are reordered via drag and drop"""
    global layers
    
    # The list is displayed from bottom (substrate) to top (air)\n    # But the layers list is maintained in the exact same order as the UI list\n    # to keep things consistent. So we don't reverse it anymore when rebuilding the global list.\n    \n    # Get the current order from the list widget\n    new_order = []\n    for i in range(layer_list_widget.count()):\n        item = layer_list_widget.item(i)\n        layer_text = item.text()\n        layer_id = int(layer_text.split(':')[0].split()[1])\n        \n        # Find the layer in the original layers list\n        for layer in layers:\n            if layer['id'] == layer_id:\n                new_order.append(layer)\n                break\n    \n    # Update the global layers list with the new order (do NOT reverse it anymore!)\n    layers = new_order
    
    print(f"Layer order updated: {[layer['id'] for layer in layers]}")
    update_stack_visualization()

def update_stack_visualization() -> None:
    """Update the visual representation of the layer stack"""
    if not layers:
        stack_visualization.setText("🟥 Substrate | Air 🟦")
        return
    
    # Build stack representation
    stack_parts = ["🟥 Substrate"]
    
    # Add layers in reverse order (from substrate to air)
    for layer in layers:
        stack_parts.append(f"{layer['material']} ({layer['thickness']}nm)")
    
    stack_parts.append("Air 🟦")
    
    stack_visualization.setText(" | ".join(stack_parts))

def connect_parameter_signals(layer: Dict[str, Any]) -> None:
    """Connect widget signals to update global parameters"""
    for param_name, widgets in layer['widgets'].items():
        def make_value_updater(name: str, value_widget: QtWidgets.QLineEdit):
            def updater():
                try:
                    params[name].value = float(value_widget.text())
                except ValueError:
                    pass
            return updater
        
        def make_vary_updater(name: str, vary_widget: QtWidgets.QCheckBox):
            def updater(state: int):
                params[name].vary = bool(state)  # Convert to boolean
            return updater
        
        def make_min_updater(name: str, min_widget: QtWidgets.QLineEdit):
            def updater():
                try:
                    params[name].min = float(min_widget.text())
                except ValueError:
                    pass
            return updater
        
        def make_max_updater(name: str, max_widget: QtWidgets.QLineEdit):
            def updater():
                try:
                    params[name].max = float(max_widget.text())
                except ValueError:
                    pass
            return updater
        
        widgets['value'].editingFinished.connect(make_value_updater(param_name, widgets['value']))
        widgets['vary'].stateChanged.connect(make_vary_updater(param_name, widgets['vary']))
        widgets['min'].editingFinished.connect(make_min_updater(param_name, widgets['min']))
        widgets['max'].editingFinished.connect(make_max_updater(param_name, widgets['max']))

def update_bound(param_name: str, bound_type: str) -> None:
    """Update parameter bounds"""
    try:
        widgets = None
        # Find widgets for this parameter
        for layer in layers:
            if param_name in layer['widgets']:
                widgets = layer['widgets'][param_name]
                break
        
        if widgets:
            bound_value = float(widgets[bound_type].text())
            
            if bound_type == 'min':
                params[param_name].min = bound_value
            elif bound_type == 'max':
                params[param_name].max = bound_value
    except ValueError:
        pass

def create_layer_parameter_widgets(layer: Dict[str, Any]) -> QtWidgets.QGroupBox:
    """Create parameter input widgets for a layer"""
    layer_params_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox(f"Layer {layer['id']}: {layer['material']}")
    layer_params_layout: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
    layer_params_group.setLayout(layer_params_layout)
    
    layer['widgets'] = {}
    
    for param_name in layer['params']:  # Iterate by names only
        # USE GLOBAL PARAMS AS SOURCE OF TRUTH
        param = params[param_name]
        
        if param_name.endswith('_d'):  # Thickness parameter
            thickness_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
            value_widget: QtWidgets.QLineEdit = QtWidgets.QLineEdit(str(param.value))
            thickness_row.addWidget(value_widget)
            
            vary_checkbox: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Vary")
            vary_checkbox.setChecked(param.vary)
            thickness_row.addWidget(vary_checkbox)
            
            min_widget: QtWidgets.QLineEdit = QtWidgets.QLineEdit(str(param.min))
            thickness_row.addWidget(QtWidgets.QLabel("Min:"))
            thickness_row.addWidget(min_widget)
            
            max_widget: QtWidgets.QLineEdit = QtWidgets.QLineEdit(str(param.max))
            thickness_row.addWidget(QtWidgets.QLabel("Max:"))
            thickness_row.addWidget(max_widget)
            
            layer_params_layout.addRow(f"Thickness (nm):", thickness_row)
            
            layer['widgets'][param_name] = {
                'value': value_widget,
                'vary': vary_checkbox,
                'min': min_widget,
                'max': max_widget
            }
        else:
            param_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
            value_widget: QtWidgets.QLineEdit = QtWidgets.QLineEdit(str(param.value))
            param_row.addWidget(value_widget)
            
            vary_checkbox: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Vary")
            vary_checkbox.setChecked(param.vary)
            param_row.addWidget(vary_checkbox)
            
            min_widget: QtWidgets.QLineEdit = QtWidgets.QLineEdit(str(param.min))
            param_row.addWidget(QtWidgets.QLabel("Min:"))
            param_row.addWidget(min_widget)
            
            max_widget: QtWidgets.QLineEdit = QtWidgets.QLineEdit(str(param.max))
            param_row.addWidget(QtWidgets.QLabel("Max:"))
            param_row.addWidget(max_widget)
            
            layer_params_layout.addRow(param_name, param_row)
            
            layer['widgets'][param_name] = {
                'value': value_widget,
                'vary': vary_checkbox,
                'min': min_widget,
                'max': max_widget
            }
    
    # Connect signals for automatic updates
    connect_parameter_signals(layer)
    
    return layer_params_group

def update_gui_with_fit_results(fit_params: Any) -> bool:
    """Update GUI parameter widgets with fit results and change color to light green"""
    try:
        for layer in layers:
            if 'widgets' not in layer:
                continue

            for param_name, widgets in layer['widgets'].items():
                if param_name in fit_params:
                    fit_param = fit_params[param_name]
                    
                    # Check if widget still exists before updating
                    if 'value' not in widgets or widgets['value'] is None:
                        continue
                    
                    try:
                        # Update the value in the GUI
                        widgets['value'].setText(f"{fit_param.value:.6f}")
                        
                        # Only change color if the parameter was varied in the fit
                        if fit_param.vary:
                            # Change background color to light green
                            widgets['value'].setStyleSheet("background-color: #C8E6C9;")
                        else:
                            # Reset to default color for fixed parameters
                            widgets['value'].setStyleSheet("")
                        
                        # Also update the global params object
                        if param_name in params:
                            params[param_name].value = fit_param.value
                            params[param_name].vary = fit_param.vary
                    except RuntimeError:
                        # Widget was deleted during the fit
                        continue
                        
        print("GUI updated with fit results")
        return True
    except Exception as e:
        print(f"Error updating GUI with fit results: {e}")
        return False

def update_parameters() -> bool:
    """Update parameters from GUI widgets with proper error handling"""
    try:
        for layer in layers:
            if 'widgets' not in layer:
                continue

            # Create a list of widget keys to safely iterate
            widget_keys = list(layer['widgets'].keys())
            for param_name in widget_keys:
                widgets = layer['widgets'][param_name]

                # Check if any widget has been deleted
                if not all(widgets.values()):
                    del layer['widgets'][param_name]  # Remove deleted widgets
                    continue

                # Get the actual parameter from global params
                if param_name in params:
                    param = params[param_name]

                    try:
                        # Debug: Print current widget values
                        print(f"Updating {param_name}: widget_value={widgets['value'].text()}, current_param_value={param.value}")

                        # Update parameter values - make sure we're reading from the value widget, not min
                        param.value = float(widgets['value'].text())
                        param.vary = widgets['vary'].isChecked()
                        param.min = float(widgets['min'].text())
                        param.max = float(widgets['max'].text())

                        # Debug: Print updated values
                        print(f"Updated {param_name}: value={param.value}, vary={param.vary}, min={param.min}, max={param.max}")

                    except ValueError as e:
                        print(f"Error updating {param_name}: {e}")
                        continue

        print("Parameters updated successfully")
        return True
    except (ValueError, RuntimeError) as e:
        print(f"Error updating parameters: {e}")
        return False

def on_layer_selected() -> None:
    """Handle layer selection and update parameter panel with state preservation"""
    # Store current parameter values before clearing
    current_params = {}
    for layer in layers:
        if 'widgets' in layer:
            for param_name, widgets in list(layer['widgets'].items()):
                if all(widgets.values()):  # Only store valid widgets
                    try:
                        current_params[param_name] = {
                            'value': widgets['value'].text(),
                            'vary': widgets['vary'].isChecked(),
                            'min': widgets['min'].text(),
                            'max': widgets['max'].text()
                        }
                    except RuntimeError:
                        # Widget was deleted during iteration
                        continue

    # Clear current parameter widgets
    for i in reversed(range(params_layout.count())):
        widget = params_layout.itemAt(i).widget()
        if widget is not None:
            widget.setParent(None)
    
    # Get selected layer
    selected_items = layer_list_widget.selectedItems()
    if selected_items:
        layer_name = selected_items[0].text()
        layer_id = int(layer_name.split(':')[0].split()[1])
        
        # Find the layer
        selected_layer = None
        for layer in layers:
            if layer['id'] == layer_id:
                selected_layer = layer
                break
        
        if selected_layer:
            # Create parameter widgets for this layer
            layer_widget = create_layer_parameter_widgets(selected_layer)
            params_layout.addWidget(layer_widget)
            
            # Restore any previously set values from the global params object
            for param_name, widgets in selected_layer['widgets'].items():
                if param_name in params:
                    param = params[param_name]
                    try:
                        # Use the actual parameter values from the global params
                        # Make sure we're using param.value, not param.min
                        widgets['value'].setText(f"{param.value:.6f}")
                        widgets['vary'].setChecked(param.vary)
                        widgets['min'].setText(f"{param.min:.6f}")
                        widgets['max'].setText(f"{param.max:.6f}")

                        # Debug output to verify we're using the right values
                        print(f"Restoring {param_name}: value={param.value}, min={param.min}, max={param.max}")

                        # Preserve any color styling that was applied (like fit result highlighting)
                        # Apply green background if this parameter was varied in the fit
                        if param.vary:
                            widgets['value'].setStyleSheet("background-color: #C8E6C9;")
                        else:
                            widgets['value'].setStyleSheet("")
                    except RuntimeError:
                        # Widget was deleted
                        continue
                else:
                    # If parameter not in global params, initialize from layer params
                    if param_name in selected_layer['params']:
                        layer_param = selected_layer['params'][param_name]
                        widgets['value'].setText(f"{layer_param.value:.6f}")
                        widgets['vary'].setChecked(layer_param.vary)
                        widgets['min'].setText(f"{layer_param.min:.6f}")
                        widgets['max'].setText(f"{layer_param.max:.6f}")

                        # Debug output
                        print(f"Initializing {param_name} from layer: value={layer_param.value}, min={layer_param.min}, max={layer_param.max}")
                        
                        # Apply green background if this parameter was varied in the fit
                        if layer_param.vary:
                            widgets['value'].setStyleSheet("background-color: #C8E6C9;")
                        else:
                            widgets['value'].setStyleSheet("")
            
            # Debug: Print all widgets that were created
            print(f"Created widgets for layer {selected_layer['id']}:")
            for param_name, widgets in selected_layer['widgets'].items():
                print(f"  {param_name}: value={widgets['value'].text()}, vary={widgets['vary'].isChecked()}, min={widgets['min'].text()}, max={widgets['max'].text()}")

def check_layer_stack() -> bool:
    """Check if layer stack has materials and update fit button state"""
    has_materials = len(layers) > 0
    fit_button.setEnabled(has_materials)
    print(f"Layer stack check: {len(layers)} layers, fit button enabled: {has_materials}")
    return has_materials

def add_new_layer() -> None:
    """Add a new layer to the system - either load from file or create new Cauchy model"""
    # Create a dialog to choose between loading file or creating new model
    choice_dialog: QtWidgets.QDialog = QtWidgets.QDialog(main_window)
    choice_dialog.setWindowTitle("Add New Layer")
    choice_dialog.setModal(True)
    
    layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
    choice_dialog.setLayout(layout)
    
    # Add title
    title_label: QtWidgets.QLabel = QtWidgets.QLabel("Choose how to add the layer:")
    title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
    layout.addWidget(title_label)
    
    # Add buttons for the two options
    load_file_button: QtWidgets.QPushButton = QtWidgets.QPushButton("📄 Load from Material File")
    load_file_button.setStyleSheet("padding: 10px; font-size: 12px;")
    
    create_new_button: QtWidgets.QPushButton = QtWidgets.QPushButton("✨ Create New Cauchy Model")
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
            ".",
            "Material Files (*.mat *.txt *.dat);;All Files (*)"
        )
        
        if not file_path:
            print("Layer addition cancelled")
            return
        
    # Try to load Cauchy parameters from the file\n        try:\n            import os\n            # Clean up the name. material_name might just be the base file name.\n            material_name = os.path.basename(file_path).split('.')[0]
        try:
            # Read the material file and parse Cauchy parameters
            with open(file_path, 'r') as f:
                lines = f.readlines()
                
            # Skip comment lines and find the parameters line
            for line in lines:
                line = line.strip()
                if line and not line.startswith('#'):
                    # Parse the Cauchy parameters
                    parts = [float(x.strip()) for x in line.split(',')]
                    if len(parts) >= 6:
                        cauchy_params = (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5])
                        break
            
            # Extract material name from filename
            material_name = file_path.split('/')[-1].split('.')[0]
            
            print(f"Loaded material {material_name} with parameters: {cauchy_params}")
            
            # Add layer with thickness 500nm by default
            add_layer(material_name, 500, cauchy_params)
            update_layer_list()
            check_layer_stack()  # Check if we can enable fit button now
            print(f"Layer added from file: {file_path}")
            
        except Exception as e:
            print(f"Error loading material file: {e}")
            # Fallback to default PMMA layer
            add_layer("PMMA", 500)
            update_layer_list()
            check_layer_stack()  # Check if we can enable fit button now
            print("Added default PMMA layer instead")
    
    def create_new_model():
        choice_dialog.accept()
        # Create dialog for new Cauchy model
        model_dialog: QtWidgets.QDialog = QtWidgets.QDialog(main_window)
        model_dialog.setWindowTitle("Create New Cauchy Model")
        model_dialog.setModal(True)
        
        model_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        model_dialog.setLayout(model_layout)
        
        # Material name
        name_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        name_label: QtWidgets.QLabel = QtWidgets.QLabel("Material Name:")
        name_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("Custom")
        name_layout.addWidget(name_label)
        name_layout.addWidget(name_edit)
        model_layout.addLayout(name_layout)
        
        # Thickness
        thickness_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        thickness_label: QtWidgets.QLabel = QtWidgets.QLabel("Thickness (nm):")
        thickness_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("500")
        thickness_layout.addWidget(thickness_label)
        thickness_layout.addWidget(thickness_edit)
        model_layout.addLayout(thickness_layout)
        
        # Cauchy parameters
        params_layout: QtWidgets.QGridLayout = QtWidgets.QGridLayout()
        params_layout.addWidget(QtWidgets.QLabel("n0:"), 0, 0)
        n0_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("1.47")
        params_layout.addWidget(n0_edit, 0, 1)
        
        params_layout.addWidget(QtWidgets.QLabel("n1:"), 1, 0)
        n1_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("47")
        params_layout.addWidget(n1_edit, 1, 1)
        
        params_layout.addWidget(QtWidgets.QLabel("n2:"), 2, 0)
        n2_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("0")
        params_layout.addWidget(n2_edit, 2, 1)
        
        params_layout.addWidget(QtWidgets.QLabel("k0:"), 3, 0)
        k0_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("0")
        params_layout.addWidget(k0_edit, 3, 1)
        
        params_layout.addWidget(QtWidgets.QLabel("k1:"), 4, 0)
        k1_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("0")
        params_layout.addWidget(k1_edit, 4, 1)
        
        params_layout.addWidget(QtWidgets.QLabel("k2:"), 5, 0)
        k2_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit("0")
        params_layout.addWidget(k2_edit, 5, 1)
        
        model_layout.addLayout(params_layout)
        
        # Buttons
        button_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        ok_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Create")
        cancel_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Cancel")
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        model_layout.addLayout(button_layout)
        
        # Connect buttons
        def on_create():
            try:
                material_name = name_edit.text()
                thickness = float(thickness_edit.text())
                cauchy_params = (
                    float(n0_edit.text()),
                    float(n1_edit.text()),
                    float(n2_edit.text()),
                    float(k0_edit.text()),
                    float(k1_edit.text()),
                    float(k2_edit.text())
                )
                
                add_layer(material_name, thickness, cauchy_params)
                update_layer_list()
                print(f"Created new layer: {material_name}, {thickness}nm")
                model_dialog.accept()
            except ValueError as e:
                QtWidgets.QMessageBox.warning(model_dialog, "Invalid Input", f"Please check your values: {e}")
        
        def on_cancel():
            model_dialog.reject()
        
        ok_button.clicked.connect(on_create)
        cancel_button.clicked.connect(on_cancel)
        
        # Show dialog
        model_dialog.exec()
        
        # After creating a new layer, check if we can enable the fit button
        check_layer_stack()
    
    load_file_button.clicked.connect(load_from_file)
    create_new_button.clicked.connect(create_new_model)
    
    # Show choice dialog
    choice_dialog.exec()

def save_current_material() -> None:
    """Save the currently selected layer's material parameters to a file"""
    try:
        # Get the currently selected layer
        selected_items = layer_list_widget.selectedItems()
        if not selected_items:
            QtWidgets.QMessageBox.warning(main_window, "No Layer Selected", "Please select a layer to save its material parameters.")
            return
        
        layer_name = selected_items[0].text()
        layer_id = int(layer_name.split(':')[0].split()[1])
        
        # Find the selected layer
        selected_layer = None
        for layer in layers:
            if layer['id'] == layer_id:
                selected_layer = layer
                break
        
        if not selected_layer:
            QtWidgets.QMessageBox.warning(main_window, "Layer Not Found", "Selected layer could not be found.")
            return
        
        # Extract Cauchy parameters from the layer
        material_name = selected_layer['material']
        
        # Get the current parameter values from the global params
        n0 = params[f"layer{layer_id}_n0"].value
        n1 = params[f"layer{layer_id}_n1"].value
        n2 = params[f"layer{layer_id}_n2"].value
        k0 = params[f"layer{layer_id}_k0"].value
        k1 = params[f"layer{layer_id}_k1"].value
        k2 = params[f"layer{layer_id}_k2"].value
        
        cauchy_params = (n0, n1, n2, k0, k1, k2)
        
        # Create file dialog to save material file
        file_dialog: QtWidgets.QFileDialog = QtWidgets.QFileDialog()
        file_path, _ = file_dialog.getSaveFileName(
            main_window,
            "Save Material File",
            f"./{material_name}.mat",
            "Material Files (*.mat);;All Files (*)"
        )
        
        if file_path:
            # Write material data to file
            with open(file_path, 'w') as f:
                # Write header with material name and description
                f.write(f"# Material: {material_name}\n")
                f.write("# Cauchy parameters: n0, n1, n2, k0, k1, k2\n")
                f.write("# Format: n0, n1, n2, k0, k1, k2\n")
                f.write("# Wavelength range: 200-2000 nm\n")
                f.write("# Created with PMMA Ellipsometry GUI\n")
                f.write("\n")
                
                # Write Cauchy parameters
                params_line = f"{cauchy_params[0]:.6f}, {cauchy_params[1]:.6f}, {cauchy_params[2]:.6f}, {cauchy_params[3]:.6f}, {cauchy_params[4]:.6f}, {cauchy_params[5]:.6f}"
                f.write(params_line + "\n")
            
            print(f"Material saved to: {file_path}")
            QtWidgets.QMessageBox.information(main_window, "Material Saved", f"Material '{material_name}' saved successfully to:\n{file_path}")
    except Exception as e:
        print(f"Error saving material: {e}")
        QtWidgets.QMessageBox.warning(main_window, "Save Error", f"Failed to save material: {e}")

def remove_selected_layer() -> None:
    """Remove the selected layer from the system"""
    selected_items = layer_list_widget.selectedItems()
    if selected_items:
        layer_name = selected_items[0].text()
        layer_id = int(layer_name.split(':')[0].split()[1])
        
        # Remove the layer
        remove_layer(layer_id)
        update_layer_list()
        check_layer_stack()  # Check if we need to disable fit button after removal
        
        # Clear parameter panel
        for i in reversed(range(params_layout.count())):
            widget = params_layout.itemAt(i).widget()
            if widget is not None:
                widget.setParent(None)
        
        print("Layer removed successfully")

def save_results() -> None:
    """Save the current results (plots and fits) to a file"""
    try:
        # Get the base filename from the loaded data file
        current_file = file_label.text().replace("Loaded: ", "")
        if current_file == "No file loaded":
            base_name = "results"
        else:
            # Extract just the filename without path
            base_name = current_file.split("/")[-1].split(".")[0]
        
        # Create default file path with results_ prefix
        default_file_path = f"./results_{base_name}.txt"
        
        # Create file dialog to save results
        file_dialog: QtWidgets.QFileDialog = QtWidgets.QFileDialog()
        file_path, _ = file_dialog.getSaveFileName(
            main_window,
            "Save Results",
            default_file_path,
            "Text Files (*.txt);;All Files (*)"
        )
        
        if not file_path:
            return
            
        # Get current fit results and layer information
        with open(file_path, 'w') as f:
            # Write header
            f.write("=== Ellipsometry Fit Results ===\n")
            f.write(f"Date: {QtCore.QDateTime.currentDateTime().toString(QtCore.Qt.DateFormat.ISODate)}\n")
            f.write("\n")
            
            # Write layer stack information
            f.write("=== Layer Stack ===\n")
            if layers:
                for layer in layers:  # From substrate to air
                    f.write(f"Layer {layer['id']}: {layer['material']} - {layer['thickness']} nm\n")
            else:
                f.write("No layers in stack\n")
            f.write("\n")
            
            # Write fit parameters
            f.write("=== Fit Parameters ===\n")
            for param_name, param in params.items():
                f.write(f"{param_name}: {param.value:.6f} (vary: {param.vary}, min: {param.min:.6f}, max: {param.max:.6f})\n")
            f.write("\n")
            
            # Write data and fit results
            if data is not None and phis is not None:
                f.write("=== Data and Fit Results ===\n")
                
                # Generate fits for each angle
                fits = [
                    model(lbda, phis[0], params),
                    model(lbda, phis[1], params),
                    model(lbda, phis[2], params)
                ]
                
                for i, phi in enumerate(phis):
                    f.write(f"\nAngle: {phi}°\n")
                    f.write("Wavelength(nm)    Psi_Data    Psi_Fit    Delta_Data    Delta_Fit\n")
                    
                    wavelengths = data.loc[phi].index.get_level_values("Wavelength").to_numpy()
                    measured_psi = data.loc[(phi, "Ψ")].to_numpy()
                    measured_delta = data.loc[(phi, "Δ")].to_numpy()
                    
                    # Get fit data
                    fit_psi = fits[i].psi[:len(wavelengths)]
                    fit_delta = fits[i].delta[:len(wavelengths)]
                    
                    # Phase the delta values
                    phased_fit_delta = fit_delta % 360
                    phased_fit_delta = np.where(phased_fit_delta > 180, phased_fit_delta - 360, phased_fit_delta)
                    phased_fit_delta = np.abs(phased_fit_delta)
                    
                    for j, wavelength in enumerate(wavelengths):
                        f.write(f"{wavelength:.2f}    {measured_psi[j]:.6f}    {fit_psi[j]:.6f}    {measured_delta[j]:.6f}    {phased_fit_delta[j]:.6f}\n")
        
        print(f"Results saved to: {file_path}")
        QtWidgets.QMessageBox.information(main_window, "Results Saved", f"Results saved successfully to:\n{file_path}")
        
        # Save plots as PNG files
        save_plots_as_png()
        
    except Exception as e:
        print(f"Error saving results: {e}")
        QtWidgets.QMessageBox.warning(main_window, "Save Error", f"Failed to save results: {e}")

def save_plots_as_png() -> None:
    """Save the current plots as a single PNG file using Qt's screenshot functionality"""
    try:
        # Get the base filename from the loaded data file
        current_file = file_label.text().replace("Loaded: ", "")
        if current_file == "No file loaded":
            base_name = "results"
        else:
            # Extract just the filename without path
            base_name = current_file.split("/")[-1].split(".")[0]
        
        # Save plots in the same directory as the results file
        # Use the same base name for consistency
        png_path = f"./results_{base_name}.png"
        
        # Use Qt's built-in screenshot functionality for the graphics layout widget
        # Get the pixmap from the graphics layout widget (contains both plots)
        pixmap = plot_widget.grab()
        
        # Save the pixmap as PNG file
        pixmap.save(png_path)
        
        print(f"Plots saved as PNG: {png_path}")
        QtWidgets.QMessageBox.information(
            main_window, 
            "Plots Saved", 
            f"Plots saved successfully as:\n{png_path}"
        )
        
    except Exception as e:
        print(f"Error saving plots as PNG: {e}")
        import traceback
        traceback.print_exc()
        QtWidgets.QMessageBox.warning(main_window, "PNG Save Error", f"Failed to save plots as PNG: {e}")

def build_model_from_layers(lbda: Any, angle: Any, params: Any) -> Any:
    """Build the optical model from current layers"""
    layer_objects = []
    
    # Build layers in the correct order (from substrate to air)
    # The layers list is already in the correct order after drag-and-drop reordering
    for layer in layers:
        # Create Cauchy material for this layer
        n0 = params[f"layer{layer['id']}_n0"]
        n1 = params[f"layer{layer['id']}_n1"]
        n2 = params[f"layer{layer['id']}_n2"]
        k0 = params[f"layer{layer['id']}_k0"]
        k1 = params[f"layer{layer['id']}_k1"]
        k2 = params[f"layer{layer['id']}_k2"]
        
        material = elli.Cauchy(n0, n1, n2, k0, k1, k2).get_mat()
        thickness = params[f"layer{layer['id']}_d"]
        
        layer_objects.append(elli.Layer(material=material, thickness=thickness))
    
    return elli.Structure(elli.AIR, layer_objects, Si)

# --- Auto fit: all logic lives in pyvaselli.autofit, this is only the button + result dialog ---
from pathlib import Path
from pyvaselli import autofit as pv_autofit, stack as pv_stack

autofit_preset_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
autofit_preset_box.addItems(pv_stack.list_presets())
autofit_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Auto fit (grid scan + least squares)")
autofit_row: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
autofit_row.addWidget(autofit_preset_box)
autofit_row.addWidget(autofit_button)
layout.insertLayout(layout.indexOf(fit_button) + 1, autofit_row)

def run_auto_fit(path: Optional[str] = None, preset: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Auto-fit the loaded file with the selected stack preset, write results/ and show summary + plot."""
    path = path or file_label.text().removeprefix("Loaded: ")
    if not Path(path).is_file():
        QtWidgets.QMessageBox.warning(main_window, "Auto fit", "Load a .dat file first")
        return None
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
    try:
        res, fit_data = pv_autofit.run(path, preset or autofit_preset_box.currentText())
        summary = pv_autofit.write_outputs(res, fit_data, "results")
    except Exception as e:
        QtWidgets.QMessageBox.warning(main_window, "Auto fit failed", str(e))
        return None
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()
    print(summary)
    dialog = QtWidgets.QDialog(main_window)
    dialog.setWindowTitle(f"Auto fit: {Path(path).name}")
    dialog_layout = QtWidgets.QVBoxLayout(dialog)
    summary_label = QtWidgets.QLabel(summary)
    summary_label.setWordWrap(True)
    summary_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
    dialog_layout.addWidget(summary_label)
    plot_label = QtWidgets.QLabel()
    plot_label.setPixmap(QtGui.QPixmap(f"results/{Path(path).stem}.fit.png").scaledToHeight(800))
    dialog_layout.addWidget(plot_label)
    dialog.show()
    return res

autofit_button.clicked.connect(lambda: run_auto_fit())

# Connect the buttons
load_button.clicked.connect(load_data)
fit_button.clicked.connect(perform_fit)

add_layer_button.clicked.connect(add_new_layer)
remove_layer_button.clicked.connect(remove_selected_layer)
layer_list_widget.itemSelectionChanged.connect(on_layer_selected)
layer_list_widget.model().rowsMoved.connect(on_layer_reordered)
save_material_button.clicked.connect(save_current_material)
save_results_button.clicked.connect(save_results)

# Initialize the layer list
update_layer_list()

# Automatically select the first layer to show its parameters
if layers and layer_list_widget.count() > 0:
    layer_list_widget.setCurrentRow(0)
    print(f"Automatically selected first layer: {layers[0]['id']}")

# Show the main window and start the Qt event loop (not on import, so the module can be tested headless)
if __name__ == "__main__":
    main_window.show()
    app.exec()
