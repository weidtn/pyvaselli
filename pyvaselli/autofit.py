"""Automatic χ² optimisation: 1-D grid scan of the thick top layer, then bounded least squares from the best
local minima. Residuals are (model - data)/σ in the fold-invariant pair N = cos2Ψ, C = sin2Ψ·cosΔ ("folded"), or
in the triplet N, C, S = sin2Ψ·sinΔ when Δ is known on the full circle (retarder data, "full")."""
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .io import full_delta, load_dat
from .materials import load_material, load_registry, material_files, save_material
from .optics import model_NC, pseudo
from .stack import load_stack, optical_model, parameters, resolve, stack_file

CAUCHY_START = {"A": 1.48, "B": 0.0045, "C": 0.0}  # generic PMMA-like start for --calibrate


def free(params, names, top=None):
    """Set ``vary`` for the given parameter names; ``n`` is an alias for the top layer's Cauchy A."""
    for name in names:
        name = f"{top}.A" if name == "n" else name
        if name not in params:
            raise KeyError(f"unknown parameter {name!r} (have: {', '.join(params)})")
        params[name]["vary"] = True


def cap_oxidation(params, cap0=10.0, cap="aSi_cap", oxide="SiO2_top"):
    """Cap consumed by oxidation: d_cap = d_cap0 - 0.44·d_oxide (0.44 nm Si per nm SiO2); oxide free."""
    for k in (f"{cap}.d", f"{oxide}.d"):
        if k not in params:
            raise KeyError(f"cap-oxidation mode needs parameter {k!r}")
    params[f"{cap}.d"].update(expr=f"max({cap0} - 0.44*{oxide}.d, 0.0)", vary=False)
    params[f"{oxide}.d"]["vary"] = True


class Cancelled(Exception):
    """Raised by a ``progress`` callback to stop the fit between stages."""


DELTA_MODES = ("auto", "folded", "full")


def fit(data, stack, registry, params, d_range=(100.0, 6000.0), step=1.0, n_minima=6, n_refine=4, floor=0.01,
        progress=None, delta_mode="folded", retarder=False):
    """Global + local fit. Returns a JSON-able result dict (without file/header info).
    ``progress(msg)`` is called before each stage ("grid scan", "refining k/N"); it may raise ``Cancelled``.
    ``delta_mode``: "folded" fits N, C; "full" fits N, C, S. ``retarder``: the data are retarder Ψ/Δ, compared with
    the model's pseudo Ψ/Δ (``optics.pseudo``)."""
    if delta_mode not in ("folded", "full"):
        raise ValueError(f"delta_mode must be 'folded' or 'full', not {delta_mode!r}")
    progress = progress or (lambda msg: None)
    t0 = time.time()
    top = f"{stack['layers'][0]['name']}.d"
    names = [k for k, p in params.items() if p["vary"] and not p["expr"]]
    lo = np.array([params[k]["min"] for k in names])
    hi = np.array([params[k]["max"] for k in names])
    wl, th = data.wl.to_numpy(), np.radians(data.ang.to_numpy())
    comps = ["N", "C", "S"] if delta_mode == "full" else ["N", "C"]
    meas = [data[k].to_numpy() for k in comps]
    errs = [np.hypot(data[f"e{k}"].to_numpy(), floor) for k in comps]

    def model(vals, d_top=None):
        funcs, d_lower, d0 = optical_model(stack, registry, vals)
        out = model_NC(funcs, d_lower, d0 if d_top is None else d_top, wl, th, vals["sigma_d"], vals["bandwidth"],
                       full=delta_mode == "full" or retarder)
        if retarder:
            out = (out[0], *pseudo(*out))
        return out[:len(comps)]

    def residuals(x):
        return np.concatenate([(m[:, 0] - d) / e for m, d, e in zip(model(resolve(params, dict(zip(names, x)))),
                                                                   meas, errs)])

    grid = None
    starts = [params[top]["value"]]
    if top in names:  # step 1: grid scan of the top-layer thickness, other parameters at start values
        progress("grid scan")
        ds = np.arange(max(d_range[0], params[top]["min"]), min(d_range[1], params[top]["max"]) + step / 2, step)
        chi = sum(((m - d[:, None]) / e[:, None]) ** 2 for m, d, e in zip(model(resolve(params), d_top=ds), meas, errs))
        chi = chi.sum(0)
        idx = np.flatnonzero((chi[1:-1] < chi[:-2]) & (chi[1:-1] <= chi[2:])) + 1
        idx = idx[np.argsort(chi[idx])][:n_minima]
        grid = {"d": ds.tolist(), "chi2": chi.tolist(), "minima": [[ds[i], chi[i]] for i in idx]}
        starts = [ds[i] for i in idx[:n_refine]] or [ds[np.argmin(chi)]]

    sols = []
    for k, d0 in enumerate(starts):  # step 2: bounded least squares from each start, all free parameters
        progress(f"refining {k + 1}/{len(starts)}")
        x0 = np.clip([d0 if k == top else params[k]["value"] for k in names], lo, hi)
        sol = least_squares(residuals, x0, bounds=(lo, hi), x_scale=[params[k]["scale"] for k in names])
        dof = len(sol.fun) - len(names)
        chi2r = float((sol.fun ** 2).sum() / dof)
        err = np.sqrt(np.diag(np.linalg.pinv(sol.jac.T @ sol.jac) * chi2r))
        sols.append({"x": sol.x, "err": err, "chi2r": chi2r, "dof": dof, "start": float(d0), "nfev": sol.nfev})
    sols.sort(key=lambda s: s["chi2r"])
    best = sols[0]

    vals = resolve(params, dict(zip(names, best["x"])))
    out, flags = {}, []
    for k, p in params.items():
        r = {"value": vals[k], "err": None, "min": p["min"], "max": p["max"], "vary": p["vary"], "expr": p["expr"]}
        if k in names:
            i = names.index(k)
            r["err"] = float(best["err"][i])
            tol = 1e-4 * (p["max"] - p["min"])
            r["at_bound"] = "min" if vals[k] - p["min"] < tol else "max" if p["max"] - vals[k] < tol else None
            r["undetermined"] = bool(r["err"] > abs(vals[k]))
            if r["at_bound"]:
                flags.append(f"{k} at {r['at_bound']} bound ({vals[k]:.4g})")
            if r["undetermined"]:
                flags.append(f"{k} undetermined (err {r['err']:.3g} > |value| {abs(vals[k]):.3g})")
        out[k] = r

    candidates, seen = [], []
    for s in sols:  # distinct minima only (same thickness within 1 nm = same minimum)
        d = vals[top] if s is best else resolve(params, dict(zip(names, s["x"])))[top]
        if all(abs(d - e) >= 1.0 for e in seen):
            seen.append(d)
            candidates.append({"d": d, "chi2r": s["chi2r"], "ratio": s["chi2r"] / best["chi2r"], "start": s["start"]})
    if len(candidates) > 1 and candidates[1]["ratio"] < 2:
        flags.append(f"ambiguous: next minimum d={candidates[1]['d']:.1f} only x{candidates[1]['ratio']:.2f} in chi2")

    return {"top": top, "free": names, "params": out, "chi2r": best["chi2r"], "dof": best["dof"],
            "npoints": len(data), "delta_mode": delta_mode, "retarder_data": retarder, "components": comps,
            "flags": flags, "candidates": candidates, "grid": grid,
            "settings": {"d_range": list(d_range), "step": step, "n_minima": n_minima, "n_refine": n_refine,
                         "floor": floor},
            "runtime_s": time.time() - t0}


def setup_params(st, registry, free_names=(), cap_ox=False, calibrate=False, cap0=10.0):
    """Parameters of stack ``st`` with the fit options applied (calibration start, freed names, cap oxidation)."""
    params = parameters(st, registry)
    top_layer = st["layers"][0]
    if calibrate:
        if registry[top_layer["material"]]["kind"] != "cauchy":
            raise ValueError("--calibrate needs a Cauchy top layer")
        for k, v in CAUCHY_START.items():
            params[f"{top_layer['name']}.{k}"].update(value=v, vary=True)
    free(params, free_names, top_layer["name"])
    if cap_ox:
        cap_oxidation(params, cap0)
    return params


def resolve_delta_mode(mode, data, head):
    """'auto' -> 'full' if Δ is known on the full circle (retarder / Δ outside 0..180), else 'folded'."""
    if mode not in DELTA_MODES:
        raise ValueError(f"delta mode must be one of {DELTA_MODES}, not {mode!r}")
    return ("full" if full_delta(data, head) else "folded") if mode == "auto" else mode


def run(path, stack="pmma_on_eb_stack", registry=None, pmma=None, free_names=(), cap_ox=False, calibrate=False,
        wlmin=None, wlmax=None, cap0=10.0, delta_mode="auto", **fit_kw):
    """Load a WVASE file, set up stack/parameters and fit. Returns (result, data)."""
    registry = dict(registry or load_registry())
    if pmma:
        registry["PMMA"] = load_material(pmma)
    st = load_stack(stack) if isinstance(stack, (str, Path)) else stack
    params = setup_params(st, registry, free_names, cap_ox, calibrate, cap0)
    top_layer = st["layers"][0]
    data, head = load_dat(path, wlmin, wlmax)
    retarder = full_delta(data, head)
    res = fit(data, st, registry, params, delta_mode=resolve_delta_mode(delta_mode, data, head), retarder=retarder,
              **fit_kw)
    if res["delta_mode"] == "full" and not retarder:
        res["flags"].append("delta mode 'full' on data without retarder: the sign of Δ is unknown, use 'folded'")
    used = {L["material"] for L in st["layers"]} | {st["substrate"]}
    used |= {registry[m][ab] for m in list(used) for ab in ("a", "b") if registry[m]["kind"] == "emix"}
    files = material_files() | ({"PMMA": Path(pmma)} if pmma else {})
    sources = {"stack": str(stack_file(stack)) if isinstance(stack, (str, Path)) else None,  # None: GUI table
               "materials": {m: str(files[m]) if m in files and load_material(files[m]) == registry[m] else None
                             for m in sorted(used)}}  # None: in-memory material (e.g. a .mat loaded in the GUI)
    res = {"file": str(path), "header": head, "wl_range": [float(data.wl.min()), float(data.wl.max())],
           "stack": st, "materials": {m: registry[m] for m in sorted(used)}, "sources": sources,
           "options": {"pmma": pmma and str(pmma), "free": list(free_names), "cap_oxidation": cap_ox,
                       "cap0": cap0, "calibrate": calibrate, "delta_mode": delta_mode}} | res
    if calibrate:
        res["material"] = calibrated_material(res, top_layer)
    return res, data


def calibrated_material(res, top_layer):
    p, name = res["params"], top_layer["name"]
    stem = Path(res["file"]).stem
    return {"name": f"PMMA_{stem}", "kind": "cauchy",
            **{k: float(f"{p[f'{name}.{k}']['value']:.8g}") for k in "ABC"},
            "errors": {k: float(f"{p[f'{name}.{k}']['err']:.3g}") for k in "ABC"},
            "comment": f"Cauchy calibration of {stem} ({res['header'].get('date', '?')}) with stack "
                       f"{res['stack']['name']}: d = {p[name + '.d']['value']:.1f} nm, "
                       f"chi2_red = {res['chi2r']:.3g}; lambda in um, k = 0"
                       + (f". DO NOT USE UNCHECKED, FLAGS: {'; '.join(res['flags'])}" if res["flags"] else "")}


def summary(res):
    p, top = res["params"], res["top"]
    parts = [f"{Path(res['file']).name}: {top}={p[top]['value']:.1f}±{p[top]['err'] or 0:.1f} nm",
             f"chi2r={res['chi2r']:.3g}"] + (["delta=full"] if res.get("delta_mode") == "full" else [])
    parts += [f"{k}={v['value']:.4g}" for k, v in p.items() if (v["vary"] or v["expr"]) and k != top]
    if len(res["candidates"]) > 1:
        c = res["candidates"][1]
        parts.append(f"next min {c['d']:.1f} (x{c['ratio']:.1f})")
    if res["flags"]:
        parts.append("FLAGS: " + "; ".join(res["flags"]))
    return " ".join(parts)


def break_wraps(delta):
    """Δ with NaN where it wraps around (±180 or 0/360), so plotted lines do not jump across the plot."""
    delta = np.array(delta, float)
    delta[1:][np.abs(np.diff(delta)) > 180] = np.nan
    return delta


def model_curves(res, data, registry=None, on_data=False):
    """{angle: (wl, Ψ, Δ)} of the fitted model, on a 1 nm grid (or at the data wavelengths). Δ is folded 0-180 in
    "folded" mode; in "full" mode it is unfolded, -180..180 or 0..360 as in the data file."""
    registry = registry or res["materials"]
    vals = {k: v["value"] for k, v in res["params"].items()}
    funcs, d_lower, d0 = optical_model(res["stack"], registry, vals)
    wlf = np.arange(np.ceil(data.wl.min()), data.wl.max() + 0.01, 1.0)
    out = {}
    for a in sorted(data.ang.unique()):
        wl = data.wl[data.ang == a].to_numpy() if on_data else wlf
        N, C, S = (x[:, 0] for x in model_NC(funcs, d_lower, d0, wl, np.radians(np.full_like(wl, a)),
                                             vals["sigma_d"], vals["bandwidth"], full=True))
        if res.get("retarder_data"):
            C, S = pseudo(N, C, S)
        psi = 0.5 * np.degrees(np.arccos(np.clip(N, -1, 1)))
        if res.get("delta_mode") == "full":
            delta = np.degrees(np.arctan2(S, C))
            out[a] = wl, psi, delta % 360 if (data.delta > 180).any() else delta
        else:
            out[a] = wl, psi, np.degrees(np.arccos(np.clip(C / np.sqrt(np.clip(1 - N ** 2, 1e-9, None)), -1, 1)))
    return out


def data_delta(res, data):
    """Data Δ as plotted: as in the file in "full" mode, folded 0-180 otherwise."""
    d = data.delta.to_numpy()
    return d if res.get("delta_mode") == "full" else np.degrees(np.arccos(np.cos(np.radians(d))))


def plot(res, data, path, registry=None):
    """Ψ and folded Δ vs λ (model on a 1 nm grid, all angles) and χ²/N vs top-layer thickness."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vals = {k: v["value"] for k, v in res["params"].items()}
    fig, ax = plt.subplots(3, 1, figsize=(9, 10))
    for i, (a, (wlf, psi, dl)) in enumerate(model_curves(res, data, registry).items()):
        sub = data[data.ang == a]
        c = f"C{i}"
        ax[0].plot(wlf, psi, c, lw=0.8)
        ax[0].plot(sub.wl, sub.psi, "o", mfc="none", color=c, ms=4, label=f"{a:.0f}°")
        ax[1].plot(wlf, break_wraps(dl), c, lw=0.8)
        ax[1].plot(sub.wl, data_delta(res, sub), "o", mfc="none", color=c, ms=4)
    ax[0].set_ylabel("Ψ (deg)")
    ax[1].set_ylabel("Δ (deg)" if res.get("delta_mode") == "full" else "Δ folded 0–180 (deg)")
    ax[1].set_xlabel("wavelength (nm)")
    ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, title="data o, model —")
    top = res["top"]
    ax[0].set_title(f"{Path(res['file']).name} [{res['stack']['name']}]: {top} = {vals[top]:.1f} nm "
                    f"(σ_d {vals['sigma_d']:.1f} nm, bw {vals['bandwidth']:.1f} nm), χ²_red {res['chi2r']:.3g}",
                    fontsize=9)
    if res["grid"]:
        ax[2].semilogy(res["grid"]["d"], np.asarray(res["grid"]["chi2"]) / (len(res.get("components", "NC"))
                                                                           * res["npoints"]), lw=0.6)
        ax[2].axvline(vals[top], color="r", lw=0.5)
        ax[2].set_xlabel(f"{top} (nm)")
        ax[2].set_ylabel("χ²/N (grid, start values)")
    else:
        ax[2].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(res, data, outdir):
    """<stem>.fit.json, <stem>.fit.png (and <stem>.material.yaml for calibrations); returns the summary line."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(res["file"]).stem
    with open(outdir / f"{stem}.fit.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    plot(res, data, outdir / f"{stem}.fit.png")
    if "material" in res:
        save_material(res["material"], outdir / f"{stem}.material.yaml")
    return summary(res)
