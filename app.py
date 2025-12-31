#!/usr/bin/env python3
import sys
import numpy as np
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QFileDialog,
    QDialog,
    QVBoxLayout,
    QComboBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QHBoxLayout,
    QListWidgetItem,
)
from PyQt6.QtCore import pyqtSignal, QObject, Qt
from ui_main_window import Ui_MainWindow
from ui_material_dialog import Ui_MaterialDialog
from core import (
    fit_data,
    build_structure,
    open_measurement,
    add_material,
    load_material_from_file,
)
from logger import setup_logging
from state import AppState
import logging
import pandas as pd
import pyqtgraph as pg
import elli
from dataclasses import replace

log = logging.getLogger("main")
pg.setConfigOptions(antialias=True, background="w", foreground="k")

implemented_dispersion_models = [
    # "Air", # This is actually not a dispersion but a material!
    "ConstantRefractiveIndex",
    "Cauchy",
    "Sellmeier",
    "Load from File",
]


class MaterialDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Add Material Layer")
        layout = QVBoxLayout()
        add_button = QPushButton("Add Material")
        self.model_combo = QComboBox()
        self.model_combo.addItems(implemented_dispersion_models)
        add_button.clicked.connect(
            lambda: self._add_mat(self.model_combo.currentText(), parent)
        )
        layout.addWidget(QLabel("Select Dispersion Model:"))
        layout.addWidget(self.model_combo)
        layout.addWidget(add_button)
        self.setLayout(layout)

    def _add_mat(self, text, parent):
        parent._on_add_material(text)
        self.accept()


class MainWindow(QMainWindow):
    materialsChanged = pyqtSignal()
    colors = [
        "blue",
        "orange",
        "green",
        "red",
        "purple",
        "brown",
        "pink",
        "gray",
        "olive",
        "cyan",
    ]
    symbols = ["o", "s", "t", "d", "+", "x"]

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.plots = [self.ui.psi_plot, self.ui.delta_plot]
        self.state = AppState()
        for plot in self.plots:
            plot.addLegend()
            plot.setLabel("bottom", "Wavelength", units="nm")
            plot.showGrid(x=True, y=True)

        # Functional wiring
        self.state._signals.data_changed.connect(self._on_data_changed)
        self.state._signals.materials_changed.connect(self._on_materials_changed)
        self.state._signals.filename_changed.connect(self._on_filename_changed)
        self.state._signals.fit_result_changed.connect(self._on_fit_result_changed)

        self.ui.open_action.triggered.connect(self._open_file)
        self.ui.save_action.triggered.connect(lambda: save_data(self.state["data"]))
        self.ui.exit_action.triggered.connect(self.close)

        self.ui.add_material_button.clicked.connect(self._show_material_dialog)
        self.ui.material_list_widget.model().rowsMoved.connect(
            self._on_material_order_changed
        )
        self.ui.material_list_widget.itemChanged.connect(self._on_material_name_edited)

        # self.ui.fit_button.clicked.connect(lambda: fit_data(self.state))
        # self.ui.save_button.clicked.connect(lambda: save_data(self.state))
        # self.ui.save_material_button.clicked.connect(lambda: None)

    def _on_add_material(self, model: str):
        """Handle adding a new material from the dialog"""
        log.info(f"Adding material with model: {model}")
        try:
            if model == "Load from File":
                file_dialog = QFileDialog()
                file_path, _ = file_dialog.getOpenFileName(
                    None, "Open Material File", "", "All Files (*)"
                )
                if not file_path:
                    return
                load_material_from_file(self.state, file_path)
            else:
                add_material(self.state, model)
        except Exception as e:
            log.error(f"Failed to add material: {e}")

    def _on_data_changed(self, data: pd.DataFrame):
        """Handle updates when data changes"""
        log.info("Data changed, updating plots.")
        log.debug(f"Data head:\n{data.head()}")
        self._plot_data(data)

    def _on_filename_changed(self, filename: str):
        """Handle updates when filename changes"""
        log.info(f"Filename changed to: {filename}")
        self.setWindowTitle(f"Ellipsometer App - {filename}")

    def _on_fit_result_changed(self, fit_result):
        raise NotImplementedError

    def _on_materials_changed(self):
        """Handle updates when materials change"""
        logging.debug("Materials changed, updating UI.")
        logging.debug(f"Materials: {self.state.materials}")
        current_row = self.ui.material_list_widget.currentRow()
        self.ui.material_list_widget.clear()
        for material in self.state.materials:
            item = QListWidgetItem(material["name"])
            item.setData(Qt.ItemDataRole.UserRole, material)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            self.ui.material_list_widget.addItem(item)

        if current_row >= 0 and current_row < self.ui.material_list_widget.count():
            self.ui.material_list_widget.setCurrentRow(current_row)
        self._update_parameter_list

    def _on_material_name_edited(self, item):
        """Update material name when editing finishes"""
        new_name = item.text().strip()
        material = item.data(Qt.ItemDataRole.UserRole)

        if new_name and material["name"] != new_name:
            # Update material in state
            materials = self.state.materials.copy()
            idx = next((i for i, m in enumerate(materials) if m == material), -1)

            if idx >= 0:
                updated_material = material.copy()
                updated_material["name"] = new_name
                materials[idx] = updated_material
                self.state.materials = materials

    def _on_material_order_changed(self):
        new_order = []
        for i in range(self.ui.material_list_widget.count()):
            item_text = self.ui.material_list_widget.item(i).text()
            name = item_text.split(" (")[0]
            for material in self.state.materials:
                if material["name"] == name:
                    new_order.append(material)
                    break

        self.state.materials = new_order

    def _update_parameters(self):
        """Update the parameters in the UI from the state"""
        current_row = self.ui.parameter_list_widget.currentRow()
        self.ui.parameter_list_widget.clear()
        for material in self.state.materials:
            self.ui.parameter_list_widget.addItem(material["name"])

        if current_row >= 0 and current_row < self.ui.parameter_list_widget.count():
            self.ui.parameter_list_widget.setCurrentRow(current_row)

    def save_material(self):
        """Adapter to functional core"""
        raise NotImplementedError

    def _plot_data(self, data: pd.DataFrame):
        """Plot measurement data on the UI plots"""
        self.ui.psi_plot.clear()
        self.ui.delta_plot.clear()

        for i, angle in enumerate(data.index.levels[0]):
            psi = data.loc[(angle, "Ψ")].to_numpy()
            delta = data.loc[(angle, "Δ")].to_numpy()
            wavelengths = (
                data.loc[angle].index.get_level_values("Wavelength").to_numpy()
            )
            self.ui.psi_plot.plot(
                wavelengths,
                psi,
                pen=None,
                symbol=self.symbols[i % len(self.symbols)],
                symbolBrush=self.colors[i % len(self.colors)],
                name=f"Ψ {angle}°",
            )
            self.ui.delta_plot.plot(
                wavelengths,
                delta,
                pen=None,
                symbol=self.symbols[i % len(self.symbols)],
                symbolBrush=self.colors[i],
                name=f"Δ {angle}°",
            )

    def _show_material_dialog(self):
        dialog = MaterialDialog(self)
        # dialog.accepted.connect(self.materialsChanged.emit)
        dialog.exec()

    def _open_file(self):
        """Open FileDialog to open an ellipsometer measurement file"""
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            None, "Open Measurement File", "", "DAT Files (*.dat);;All Files (*)"
        )
        if not file_path:
            return
        try:
            open_measurement(self.state, file_path)
        except Exception as e:
            log.error(f"Failed to load measurement: {e}")

    def _update_parameter_list(self):
        """Update parameter list in the UI"""
        row = self.ui.parameter_list_widget.currentRow()
        if row < 0:
            return

        material = self.state.materials[row]
        self.ui.parameter_list_widget.clear()

        for param in material["parameters"]:
            item = QListWidgetItem(f"{param['name']}: {param['value']:.4e}")
            item.setData(Qt.ItemDataRole.UserRole, param)
            self.ui.parameter_list_widget.addItem(item)


def save_data():
    pass


def main():
    root_logger = setup_logging(
        level=logging.DEBUG if "--debug" in sys.argv else logging.INFO
    )
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
