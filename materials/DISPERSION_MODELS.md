# Material Format Options for PyVaselli

## Current Situation

The pyvaselli GUI (`gui.py`) is currently hardcoded to use Cauchy dispersion models for all materials. While this works for dielectrics (PMMA, SiO2), it's **physically inappropriate for metals** (Cu, IrMn, CoFe) because:

- **Cauchy model**: Designed for transparent dielectric materials where refractive index varies slowly with wavelength
  - n(λ) = n₀ + n₁/λ² + n₂/λ⁴
  - Cannot properly model frequency-dependent absorption in metals

- **Metals**: Require models that account for free-electron response (Drude) or interband transitions (Lorentz)
  - Strong wavelength-dependent absorption
  - Complex dispersion with plasmonic effects

## Available Dispersion Models in `elli`

| Model | Best For | Parameters |
|-------|----------|------------|
| **ConstantRefractiveIndex** | All materials (constant n+ik) | n (real), k (imaginary) |
| **Cauchy** | Transparent dielectrics | n₀, n₁, n₂ (real only) |
| **Sellmeier** | Dielectrics with dispersion | A, B coefficients |
| **DrudeEnergy** | Metals (free electron) | ε∞, ωp, γ (electron density) |
| **LorentzEnergy** | Semiconductors, absorbing materials | resonant oscillators |
| **TaucLorentz** | Amorphous semiconductors | bandgap + Lorentz |

## Recommended Approach

### Option 1: Output Format with ConstantRefractiveIndex (Recommended)

Create material files in a simple format that stores the complex refractive index:

```
# Material: Copper (Cu)
# Dispersion: constant
# n_real, n_imag
# Wavelength range: visible

0.270, 3.40
```

**Pros:**
- Simple and universal
- Handles all materials (dielectrics and metals)
- No fitting required for wavelength-independent data
- Easy to update with measured values

**Cons:**
- Does not account for wavelength dispersion (may need separate files for different wavelengths)

### Option 2: Multi-Format Material Files

Support both Cauchy and Drude/Lorentz models by including a model identifier:

```
# Material: Copper (Cu)
# Model: drude_energy
# Parameters: eps_inf, omega_plasma, gamma
# Units: eV

1.0, 8.5, 0.07
```

**Pros:**
- Physically accurate for metals
- Can model wavelength dispersion
- More accurate for future experiments

**Cons:**
- Requires modification of gui.py to handle multiple model types
- More complex parameter fitting

## Current Material Files

The existing `.mat` files in `materials/` directory use Cauchy format:
```
n0, n1, n2, k0, k1, k2
```

This creates a quasi-Cauchy model for metals by treating them as wavelength-independent:
- n₀ = real part
- k₀ = imaginary part (extinction)
- n₁, n₂, k₁, k₂ = 0

**This works for a first approximation** but is not physically rigorous.

## Recommended Materials for Your Stack

| Material | Real (n) | Imaginary (k) | Best Model |
|----------|----------|---------------|------------|
| Air | 1.000 | 0.000 | Constant |
| PMMA | 1.490 | 0.000 | Cauchy or Sellmeier |
| Si | 3.882 | 0.019 | Sellmeier or Tabulated |
| SiO2 | 1.457 | 0.000 | Cauchy-Sellmeier |
| Cu | 0.270 | 3.400 | Drude or Constant |
| IrMn | 2.100 | 2.800 | Constant or Drude |
| CoFe | 2.600 | 3.100 | Constant or Drude |

## Implementation Options

### Quick Fix (No GUI Changes)

Keep using the current Cauchy format with zero dispersion coefficients. This is acceptable for:
- Narrow wavelength ranges (single-experiment fits)
- Materials with weak dispersion
- Initial exploratory fitting

### Proper Fix (GUI Modification Required)

Modify `gui.py` to:
1. Detect material type from file header
2. Load appropriate dispersion model (Constant, Cauchy, Drude)
3. Update parameter widgets based on model type
4. Handle different parameter sets during fitting

## Wavelength-Dependent Data Sources

For accurate modeling across wavelength ranges, consider:

**Built-in databases:**
```python
rii_db = elli.db.RII()
si = rii_db.get_mat("Si", "Schinke")
au = rii_db.get_mat("Au", "Johnson")
```

**Tabulated optical constants:**
- RefractiveIndex.info database
- Palik handbook
- SOPRA database

## Recommendation

For your immediate needs with the existing experimental data:
1. **Use ConstantRefractiveIndex materials** (simplest and most accurate for constant n)
2. Keep the current generic Cauchy format as a workaround
3. Document materials with measured wavelength ranges
4. Consider wavelength dispersion for future multi-wavelength experiments