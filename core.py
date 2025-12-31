#!/usr/bin/env python3
import numpy as np
from lmfit import minimize, fit_report
import elli
import pandas as pd
import logging
from dataclasses import replace
from state import AppState
from elli.dispersions.base_dispersion import BaseDispersion

log = logging.getLogger("core")


def load_material_from_file(state: AppState, file_path: str) -> AppState:
    logging.info(f"Loading material from file: {file_path}")
    """This is what a file looks like:

    # Material: PMMA
    # Cauchy parameters: n0, n1, n2, k0, k1, k2
    # Format: n0, n1, n2, k0, k1, k2
    # Wavelength range: 200-2000 nm
    # Created with PMMA Ellipsometry GUI

    1.470000, 47.000000, 0.000000, 0.000000, 0.000000, 0.000000
    """
    try:
        with open(file_path, "r") as f:
            lines = f.readlines()
            material_name = lines[0].strip().split(":")[1].strip()
            params_line = lines[5].strip()
            params = [float(x) for x in params_line.split(",")]
            if len(params) != 6:
                raise ValueError("Expected 6 Cauchy parameters in the file.")
            dispersion = elli.Cauchy(
                n0=params[0],
                n1=params[1],
                n2=params[2],
                k0=params[3],
                k1=params[4],
                k2=params[5],
            )
            new_materials = state.materials.copy()
            new_materials.append(
                {
                    "name": material_name,
                    "model": "Cauchy",
                    "dispersion": dispersion,
                }
            )
            state.materials = new_materials
    except Exception as e:
        logging.error(f"Error loading material from file: {e}")
        raise ValueError(f"Error loading material from file: {e}")


def create_material_dispersion(model: str) -> BaseDispersion:
    """Create dispersion object with embedded parameter metadata"""
    disp = elli.DispersionFactory.get_dispersion(model)

    # Add parameter metadata to dispersion object
    disp.param_info = []
    for name, value in disp.single_params.items():
        disp.param_info.append({"name": name, "value": value, "type": "single"})

        for osc_idx, osc in enumerate(disp.rep_params):
            for name, value in osc.items():
                disp.param_info.append(
                    {
                        "name": f"osc{osc_idx}_{name}",
                        "value": value,
                        "type": "oscillator",
                    }
                )

    return disp


def add_material(state: AppState, model: str) -> None:
    logging.info(f"Adding material with model: {model}")
    try:
        dispersion = create_material_dispersion(model)
        state.materials = [
            *state.materials,
            {
                "name": f"{model} Layer",
                "model": model,
                "dispersion": dispersion,
                "parameters": dispersion.param_info,  # Store directly with material
            },
        ]
    except Exception as e:
        logging.error(f"Error adding material: {e}")


def fit_data():
    pass


def build_structure():
    """Build an ellipsometer structure from the application state.

    Args:
        state (dict): Application state containing layer parameters.
    Returns:
        elli.Structure: Constructed ellipsometer structure.
    """
    raise NotImplementedError("build_structure function is not yet implemented.")


def open_measurement(state: AppState, file_path: str) -> None:
    """Load ellipsometer measurement data from a file.

    TODO: Support multiple file formats.
    Args:
        file_path (str): Path to the measurement file.
    Returns:
        pd.DataFrame: DataFrame containing the measurement data.
    """
    log.info(f"Loading measurement from {file_path}")
    try:
        file_type = determine_file_type(file_path)
        if file_type == "woollam":
            state.filename = file_path
            state.data = elli.read_woollam_psi_delta(file_path)
    except Exception as e:
        log.error(f"Error loading measurement: {e}")
        raise


def determine_file_type(file_path: str) -> str:
    """Determine the type of the measurement file.

    TODO: Extend to support more file types.
    Args:
        file_path (str): Path to the measurement file.
    Returns:
        str: Type of the file (e.g., 'woollam', 'horiba', etc.)
    """
    with open(file_path, "r") as f:
        # Read second line for Woollam files
        second_line = f.readlines()[1]
        if "VASE" in second_line:
            log.info("File identified as Woollam format.")
            return "woollam"
        else:
            log.info("File type is unknown.")
            return "unknown"
