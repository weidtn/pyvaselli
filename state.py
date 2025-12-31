#!/usr/bin/env python3
from dataclasses import dataclass, field
from typing import Any, Optional, List, Dict
import numpy as np
import pandas as pd
from PyQt6.QtCore import QObject, pyqtSignal


class StateSignals(QObject):
    data_changed = pyqtSignal(pd.DataFrame)
    materials_changed = pyqtSignal(list)
    filename_changed = pyqtSignal(str)
    fit_result_changed = pyqtSignal(object)


@dataclass
class AppState:
    _signals: StateSignals = StateSignals()
    _data: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    _filename: str = field(default="")
    _materials: List[Dict[str, Any]] = field(default_factory=list)
    _fit_result: Optional[Any] = None

    @property
    def data(self) -> pd.DataFrame:
        return self._data

    @data.setter
    def data(self, value: pd.DataFrame):
        self._data = value
        self._signals.data_changed.emit(value.copy())  # copy for immutability

    @property
    def filename(self) -> str:
        return self._filename

    @filename.setter
    def filename(self, value: str):
        self._filename = value
        self._signals.filename_changed.emit(value)

    @property
    def materials(self) -> List[Dict[str, Any]]:
        return self._materials

    @materials.setter
    def materials(self, value: List[Dict[str, Any]]):
        self._materials = value
        self._signals.materials_changed.emit(value.copy())

    @property
    def fit_result(self) -> Optional[Any]:
        return self._fit_result

    @fit_result.setter
    def fit_result(self, value: Optional[Any]):
        self._fit_result = value
        self._signals.fit_result_changed.emit(value)
