# pyvaselli

Fitting of J.A. Woollam VASE data (WVASE32 `.dat` export) for resist layers (PMMA) on Si and on
sputtered multilayer chips. Two parts:

- `gui.py` — interactive pyqtgraph GUI: the layer table is a pyvaselli stack, **Start Fit** runs the automatic
  fit below (the only fit routine; the old lmfit/elli path is gone).
- `pyvaselli/` — GUI-independent package with the automatic fit (`pyvaselli-fit` command).

## Install

```bash
python3 -m venv ~/venvs/pyvaselli
~/venvs/pyvaselli/bin/pip install -e .      # numpy, scipy, pandas, pyyaml, pyElli[fitting], PyQt6, ...
```

## GUI

```bash
python gui.py
```

Everything the CLI can do is in the window (left: controls, right: plots and results):

1. **Load Data File** — WVASE `.dat` via `pyvaselli.io.load_dat`; the label shows date, angles, λ range and
   whether a retarder was used (full header in the tooltip).
2. **Stack preset** — picking one loads `stacks/<name>.yaml` into the layer table (the first preset is loaded at
   start). The table *is* the stack: it lists layers **bottom (substrate) → top (air)**, drag to reorder; the
   stack files list them the other way round. Substrate is a registry material, ambient is air.
   Select a layer to edit its name, material (dropdown = every `materials/*.yaml`) and parameters, each with
   value / min / max / vary: `d` for all layers, plus A, B, C (λ in µm) for Cauchy materials and n, k for
   constant ones. **Add Layer** puts a layer on top: a registry material (pick `Cauchy` for a new Cauchy model)
   or a material file — `.yaml` or a legacy `.mat` (converted: pyElli Cauchy n0, n1, n2 → A = n0,
   B = n1·1e-4 µm², C = n2·1e-5 µm⁴; dispersion-free n + ik → constant; Drude/Lorentz `.mat` are refused).
   **Save Current Material** writes the selected layer's material with the table values as
   `materials/<name>.yaml`; **Save Stack…** writes the table as a preset into `stacks/`.
3. **Fit controls** — top-layer d scan range/step (100–6000/1 nm), grid minima kept/refined (6/4), wavelength
   range, *free PMMA index* (Cauchy A of the top layer, `--free n`), *cap oxidation* (only if the stack has
   `aSi_cap` and `SiO2_top`; d_cap0 editable, the resulting `expr` is shown read-only in the aSi_cap row),
   *calibrate* (top-layer A, B, C free), σ_d and bandwidth rows. The table's vary/min/max are honoured.
4. **Start Fit** — runs `pyvaselli.autofit` in a worker thread (~40 s for a full grid; the window stays usable),
   progress "grid scan" / "refining k/N"; **Cancel** stops after the current stage.
5. **Results** — fitted values go back into the table (green, with ± errors), Ψ and Δ (folded 0–180°) plots get
   the model on a 1 nm grid for every angle, the third plot is χ²/N vs d from the grid scan (red dots: kept
   minima, line: result), and the box below shows d ± err, χ²_red, dof, **flags** (at bound, undetermined,
   ambiguous) and the candidate minima. After a calibration the GUI offers to save the fitted material to
   `materials/`. **Save Results** asks for a directory and writes the CLI outputs (`<stem>.fit.json`,
   `<stem>.fit.png`, `<stem>.material.yaml` for calibrations) plus `results_<stem>.txt` (stack, parameters,
   data vs model table) and `results_<stem>.png` (the GUI plots).

Scripted/headless use: `gui.run_auto_fit(path, preset, outdir="results")` loads, fits and saves the same way.

## Automatic fit (`pyvaselli-fit`)

```bash
# PMMA thickness on the exchange-bias chips (default preset), batch over many files
pyvaselli-fit data/*.dat --stack pmma_on_eb_stack --out results/

# narrower thickness search, other PMMA calibration, ignore UV
pyvaselli-fit 2023_0418_pmma.dat --range 1000 6000 --pmma materials/pmma_100gl.yaml --wlmin 350

# also fit the top oxide / the PMMA index (Cauchy A of the top layer)
pyvaselli-fit 2023_0418_pmma.dat --free SiO2_top.d --free n

# a-Si cap consumed by oxidation: d_aSi = 10 nm - 0.44 d_SiO2top, top oxide free
pyvaselli-fit 2023_0418_pmma.dat --cap-oxidation

# calibrate a new PMMA solution on bare Si: fits Cauchy A, B, C + d, writes results/<file>.material.yaml
pyvaselli-fit pmma_anisol_100gl.dat --stack pmma_on_si --calibrate
```

Without installing: `python -m pyvaselli.cli ...`. `pyvaselli-fit -h` lists all options
(`--step`, `--minima`, `--refine`, `--wlmax`).

What it does:

1. **Grid scan** of the top (thick) layer thickness over `--range` (default 100–6000 nm, 1 nm steps) with all other
   parameters at their start values; the `--minima` (6) lowest *local* minima of χ² are kept. The scan is
   vectorised: the stack below the top layer is computed once, all thicknesses in chunks (~20 s for 6000 steps on the EB stack).
2. **Refinement**: bounded `scipy.optimize.least_squares` (per-parameter `x_scale`) of all free parameters from
   each of the best `--refine` (4) minima.
3. The lowest reduced χ² wins. Reported: values, 1σ errors from (JᵀJ)⁻¹·χ²_red, χ²_red, dof, the other distinct
   minima with their χ² ratio (ambiguity check; flagged if < 2×), the χ²-vs-d grid curve, and **flags** for every
   parameter that ends on a bound or whose error exceeds its value (undetermined).

Outputs per file: `<stem>.fit.json` (parameters, errors, flags, χ², grid curve, file header, stack and material
definitions used), `<stem>.fit.png` (Ψ and folded Δ vs λ with model on a 1 nm grid, all angles; χ²/N vs d),
one summary line on stdout, e.g.

```
2023_0418_pmma.dat: PMMA.d=3352.7±0.4 nm chi2r=45.7 aSi_cap.d=5.925 sigma_d=18.82 bandwidth=3.34 next min 3693.4 (x16.7)
```

From Python: `res, data = pyvaselli.autofit.run(path, "pmma_on_eb_stack", free_names=["SiO2_top.d"])`.

## Materials (`materials/*.yaml`)

Small YAML files, one per material, with a `comment` field for the source; loaded by `name`:

| name | kind | source |
|---|---|---|
| `Si` | rii | Si / Green-2008 (substrate) |
| `SiO2` | rii | SiO2 / Malitson (native oxides) |
| `a-Si` | rii | Si / Pierce (sputtered Si cap) |
| `Cu`, `Co`, `Fe`, `Mn` | rii | Johnson |
| `CoFe` | emix | Co70Fe30 as ε = 0.7 ε_Co + 0.3 ε_Fe (`f` is a parameter) |
| `IrMn` | rii | Mn / Johnson — **stand-in** for Ir20Mn80 (no IrMn data in the DB) |
| `PMMA` | cauchy | A 1.479618, B 0.0037891 µm², C 7.97e-5 µm⁴ — calibration of `testdata/pmma_anisol_100gl.dat` (100 g/L in anisole, 2025-07-23) |
| `Cauchy`, `Constant` | cauchy / constant | generic templates |

Kinds: `rii` (`book`, `page` in the refractiveindex.info database bundled with pyElli, interpolated on
250–1100 nm; a missing entry or data outside that range is an error, never a silent fallback),
`cauchy` (`A`, `B`, `C`; n = A + B/λ² + C/λ⁴ with λ in µm, k = 0), `constant` (`n`, `k`),
`emix` (`a`, `b`, `f`). A `--calibrate` run writes a new Cauchy material file; copy it into `materials/`
(with a unique `name`) or pass it with `--pmma`.

## Stacks (`stacks/*.yaml`)

New stacks need no code: copy a preset and edit it. Layers are listed top (below air) to bottom; the first layer
is the thick one that is grid-scanned and carries the thickness non-uniformity.

```yaml
name: pmma_on_si
ambient: 1.0
substrate: Si
layers:
  - name: PMMA                 # parameter names: PMMA.d, PMMA.A, ...
    material: PMMA
    d: {value: 1000, min: 10, max: 10000, vary: true}
    # A: {value: 1.48, min: 1.4, max: 1.6, vary: true}   # override/fit a material parameter
  - name: SiO2
    material: SiO2
    d: 2.0                     # plain number = fixed
depol:
  sigma_d: {value: 1.0, min: 0, max: 200, vary: true}    # nm
  bandwidth: {value: 2.0, min: 0, max: 20, vary: true}   # nm FWHM
```

Every parameter has `value`, `min`, `max`, `vary` (default false), optional `scale` (least-squares `x_scale`) and
optional `expr`, a formula of other parameters, e.g. `expr: "max(10 - 0.44*SiO2_top.d, 0)"` (this is what
`--cap-oxidation` sets). Missing bounds default to physical ranges (d 0–20000 nm, A 1–3, k ≥ 0, ...).

Presets:

- `pmma_on_si`: air / PMMA (fit d) / SiO2 2 nm (fixed) / Si — used for the PMMA calibration.
- `pmma_on_eb_stack`: air / PMMA (fit d) / SiO2_top (0 nm, fixed) / aSi_cap (fit, 10 nm start) / CoFe 10 /
  IrMn 30 / Cu 10 / SiO2_bot 2 nm / Si. Sputter stack of chips 2023_0416/0418/0421 from the Z400-1 logs
  (Cu 10 / IrMn 30 / CoFe 10 / Si 10 nm).

## Physics notes

- **No retarder (`AutoRetarder=0`)**: Δ is only known in 0–180°. The fit therefore uses the fold-invariant pair
  N = cos 2Ψ, C = sin 2Ψ cos Δ, with errors propagated from σΨ, σΔ plus a floor of 0.01 in quadrature.
- **Optics**: own vectorised characteristic-matrix (Abelès) solver (`pyvaselli/optics.py`), checked against
  `elli.Structure.evaluate` to < 1e-6° (pyElli is too slow for the grid scan). Its rp has the opposite sign to
  WVASE/pyElli, hence C = −2 Re(rp rs*)/(|rs|²+|rp|²).
- **Depolarisation**: N and C are intensity-averaged (9×9 Gauss–Hermite nodes) over a Gaussian thickness
  non-uniformity σ_d of the top layer and a Gaussian monochromator bandwidth (FWHM); both are fit parameters. This
  is what lets thick-film fringes reach χ²_red ≈ 46 instead of thousands.
- **PMMA/SiO2 degeneracy**: a thin top oxide under several µm of PMMA is optically almost indistinguishable from a
  slightly thicker PMMA layer; freed, `SiO2_top.d` runs to 0 with an error of ~12 nm and is flagged. Use
  `--cap-oxidation` (physically motivated constraint) or keep it fixed.
- **IrMn** is modelled with Mn optical constants (approximation). Under 10 nm CoFe and an a-Si cap its influence
  on the PMMA thickness is small, but the a-Si cap thickness absorbs part of the error.
- Reference result, chip 2023_0418: PMMA 3352.7 ± 0.4 nm, σ_d 18.8 nm, bandwidth 3.3 nm, a-Si 5.9 nm,
  χ²_red 45.7; next minimum ≥ 16× worse. The original analysis scripts are in `reference/`.

## Tests

```bash
python -m pytest -m "not slow"   # seconds
python -m pytest                 # + full fits, a few minutes
```
