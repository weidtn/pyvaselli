"""WVASE32 ``.dat`` reader: 4 header lines, then ``wl angle psi delta σpsi σdelta`` (tab separated, CRLF)."""
import re

import numpy as np
import pandas as pd

UNITS = {"angstroms": 0.1, "nanometers": 1.0, "nm": 1.0}


def read_header(path):
    with open(path, errors="replace") as f:
        lines = [f.readline().strip() for _ in range(4)]
    head = {"comment": lines[0], "method_line": lines[1], "original": lines[2], "units": lines[3]}
    m = re.match(r"VASEmethod\[(.*)\]", lines[1])
    if m:
        items = [s.strip() for s in m.group(1).split(",")]
        head["method"] = {k: v for k, _, v in (s.partition("=") for s in items if "=" in s)}
        head["flags"] = [s for s in items[:-1] if "=" not in s]  # e.g. 'Isotropic'
        head["date"] = items[-1]
    head["auto_retarder"] = head.get("method", {}).get("AutoRetarder", "0") != "0"
    return head


def load_dat(path, wlmin=None, wlmax=None):
    """DataFrame (wl [nm], ang, psi, delta, epsi, edelta, N, C, S, eN, eC, eS) and the header dict.
    N = cos2Ψ, C = sin2Ψ·cosΔ are invariant under the Δ -> 360-Δ fold of a retarder-less measurement;
    S = sin2Ψ·sinΔ is only meaningful if Δ is known on the full circle (``full_delta``)."""
    head = read_header(path)
    scale = UNITS.get(head["units"].lower())
    if scale is None:
        raise ValueError(f"{path}: unknown wavelength unit line {head['units']!r}")
    d = pd.read_csv(path, sep="\t", skiprows=4, header=None, usecols=range(6),
                    names=["wl", "ang", "psi", "delta", "epsi", "edelta"])
    d["wl"] *= scale
    if wlmin is not None:
        d = d[d.wl >= wlmin]
    if wlmax is not None:
        d = d[d.wl <= wlmax]
    d = d.reset_index(drop=True)
    p, D = np.radians(d.psi), np.radians(d.delta)
    ep, eD = np.radians(d.epsi), np.radians(d.edelta)
    d["N"] = np.cos(2 * p)
    d["C"] = np.sin(2 * p) * np.cos(D)
    d["S"] = np.sin(2 * p) * np.sin(D)
    d["eN"] = np.abs(2 * np.sin(2 * p)) * ep
    d["eC"] = np.hypot(2 * np.cos(2 * p) * np.cos(D) * ep, np.sin(2 * p) * np.sin(D) * eD)
    d["eS"] = np.hypot(2 * np.cos(2 * p) * np.sin(D) * ep, np.sin(2 * p) * np.cos(D) * eD)
    return d, head


def full_delta(data, head):
    """True if Δ is known on the full circle: retarder used (header) or Δ data outside 0..180°."""
    return bool(head.get("auto_retarder") or ((data.delta < 0) | (data.delta > 180)).any())
