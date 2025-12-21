#!/usr/bin/env python3
import elli
from elli.fitting import ParamsHist, fit
import glob
import numpy as np
from lmfit import minimize, fit_report
import matplotlib.pyplot as plt
import matplotlib as mpl
import time

mpl.use("qtagg")

files = sorted(glob.glob("./75gperliter/*.dat"))

file = files[0]
print(file)

data = elli.read_woollam_psi_delta(file).loc[:, slice(0, 1450), :]
phis = data.index.get_level_values("Angle of Incidence").unique()

lbda = data.index.get_level_values("Wavelength").to_numpy()

rii_db = elli.db.RII()
Si = rii_db.get_mat("Si", "Schinke")
SiO2 = rii_db.get_mat("SiO2", "Malitson")
PMMA = rii_db.get_mat("poly(methyl_methacrylate)", "Zhang-Mitsubishi")

# SiO2 natural oxidation layer
params = ParamsHist()
params.add("SiO2_n0", value=1.452, min=-100, max=100, vary=False)
params.add("SiO2_n1", value=36.0, min=-40000, max=40000, vary=False)
params.add("SiO2_n2", value=0, min=-40000, max=40000, vary=False)
params.add("SiO2_k0", value=0, min=-100, max=100, vary=False)
params.add("SiO2_k1", value=0, min=-40000, max=40000, vary=False)
params.add("SiO2_k2", value=0, min=-40000, max=40000, vary=False)

params.add("SiO2_d", value=1, min=1, max=5, vary=True)

# PMMA layer
params.add("PMMA_n0", value=1.47, min=1.2, max=1.6, vary=True)
params.add("PMMA_n1", value=47, min=10, max=100, vary=True)
params.add("PMMA_n2", value=0, min=-1, max=2, vary=True)
params.add("PMMA_k0", value=0, min=-100, max=100, vary=False)
params.add("PMMA_k1", value=0, min=-40000, max=40000, vary=False)
params.add("PMMA_k2", value=0, min=-40000, max=40000, vary=False)

params.add("PMMA_d", value=1000, min=0, max=1500, vary=True)


def model(lbda, angle, params):
    SiO2 = elli.Cauchy(
        params["SiO2_n0"],
        params["SiO2_n1"],
        params["SiO2_n2"],
        params["SiO2_k0"],
        params["SiO2_k1"],
        params["SiO2_k2"],
    ).get_mat()
    PMMA = elli.Cauchy(
        params["PMMA_n0"],
        params["PMMA_n1"],
        params["PMMA_n2"],
        params["PMMA_k0"],
        params["PMMA_k1"],
        params["PMMA_k2"],
    ).get_mat()

    Layer = [
        elli.Layer(material=PMMA, thickness=params["PMMA_d"]),
        elli.Layer(material=SiO2, thickness=params["SiO2_d"]),
    ]

    return elli.Structure(elli.AIR, Layer, Si).evaluate(
        lbda, angle, solver=elli.Solver2x2
    )


def angular_diff(measured, computed):
    diff = np.abs(measured - computed)
    return np.minimum(diff, 180 - diff)  # wrap to smallest interval


def fit_function(params, lbda, data):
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


print("Starting fit...")
t_start = time.time()
out = minimize(fit_function, params, args=(lbda, data), method="leastsq")
t_end = time.time()
print(f"Fit completed in {t_end - t_start:.2f} seconds")

print(fit_report(out))

fit_1 = model(lbda, phis[0], out.params)
fit_2 = model(lbda, phis[1], out.params)
fit_3 = model(lbda, phis[2], out.params)

phased_fit_delta = fit_1.delta % 360  # Reduce to [0°,360°]
phased_fit_delta[phased_fit_delta > 180] -= 360  # Shift to [-180°,180°] for continuity
phased_fit_delta = np.abs(phased_fit_delta)  # Convert neg to positive equivalence

# Get the wavelength range for the first angle to avoid line connection issues
angle_lbda = data.loc[phis[0]].index.get_level_values("Wavelength").to_numpy()

# Find the corresponding fit values for this wavelength range
psi_fit_for_angle = []
delta_fit_for_angle = []

# Create a mapping from wavelength to fit values
fit_wavelengths = lbda
for wavelength in angle_lbda:
    # Find the closest wavelength in the fit data
    idx = np.argmin(np.abs(fit_wavelengths - wavelength))
    psi_fit_for_angle.append(fit_1.psi[idx])
    delta_fit_for_angle.append(phased_fit_delta[idx])

fig, ax = plt.subplots()

# Plot the data points for psi and delta using loops
for i, phi in enumerate(phis):
    ax.plot(data.loc[(phi, "Ψ")], ".", c=f"C{i}", label=f"Data Ψ {phi}°")
    ax.plot(data.loc[(phi, "Δ")], ".", c=f"C{i}", label=f"Data Δ {phi}°")

# Extract lbda values for each angle using pandas slicing
lbda_angles = [data.loc[phi].index.get_level_values("Wavelength").to_numpy() for phi in phis]

# Store all fits in a list
fits = [fit_1, fit_2, fit_3]

# Plot the fits for psi and delta for each angle using loops
for i, phi in enumerate(phis):
    # Plot the fits for psi
    ax.plot(lbda_angles[i], fits[i].psi[:len(lbda_angles[i])], c=f"C{i}", label=f"Fit Ψ {phi}°")

    # Plot the fits for delta
    phased_fit_delta = fits[i].delta % 360
    phased_fit_delta = np.where(phased_fit_delta > 180, phased_fit_delta - 360, phased_fit_delta)
    phased_fit_delta = np.abs(phased_fit_delta)
    ax.plot(lbda_angles[i], phased_fit_delta[:len(lbda_angles[i])], c=f"C{i}", label=f"Fit Δ {phi}°")

ax.legend()

plt.show()
