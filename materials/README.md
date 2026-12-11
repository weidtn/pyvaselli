# Material Files for PyVaselli

This directory contains material definition files for ellipsometry fitting.
Two formats are available:

## File Formats

### 1. Cauchy Format (.mat)
Original format compatible with the current pyvaselli GUI implementation.

**Format:**
```
# Comment lines (optional)
n0, n1, n2, k0, k1, k2
```

**Purpose:**
- Designed for the current GUI that uses `elli.Cauchy()`
- Can handle constant refractive indices via quasi-Cauchy model
- n0 = real part, k0 = imaginary part, others = 0

**Use case:** Work with current GUI without modification

### 2. Complex Format (_complex.mat)
Recommended format stores complex refractive index directly.

**Format:**
```
# Material: Name
# Dispersion: constant
# n_real, n_imaginary

1.490, 0.000
```

**Purpose:**
- Uses `elli.ConstantRefractiveIndex` - physically appropriate for all materials
- Simple and universal
- Handles dielectrics and metals correctly

**Use case:** Better physical accuracy, especially for metals

**Note:** This format requires modifying gui.py to recognize and use ConstantRefractiveIndex.

## Materials Available

### Drude Format Files (_drude.mat)
Physically appropriate Drude models for metals.

| Material     | Filename         | A (eV²) | gamma (eV) | eps_inf | Notes                          |
|--------------|------------------|---------|------------|---------|--------------------------------|
| Cu           | cu_drude.mat     | 72.25   | 0.07       | 1.0     | High conductivity, low damping |
| IrMn         | irmn_drude.mat   | 51.84   | 0.12       | 1.5     | Antiferromagnetic alloy        |
| CoFe         | cofe_drude.mat   | 46.24   | 0.10       | 1.5     | Ferromagnetic alloy            |

### Drude+Lorentz Files (_drude_lorentz.mat)
Most accurate models combining free electrons and interband transitions.
**Format**: A_drude, gamma_drude, A_lorentz, gamma_lorentz, E (eV), eps_inf

| Material     | Filename                 | A (eV²) | gamma (eV) | eps_inf | Notes                          |
|--------------|--------------------------|---------|------------|---------|--------------------------------|
| Cu           | cu_drude_lorentz.mat     | 72.25   | 0.07       | 1.0     | Includes interband transitions |
| IrMn         | irmn_drude_lorentz.mat   | 51.84   | 0.12       | 1.5     | Alloy with d-electron effects  |
| CoFe         | cofe_drude_lorentz.mat   | 46.24   | 0.10       | 1.5     | Magnetic alloy contributions   |

## Layer Stack Configuration

Based on the experimental setup in `fit_pmma_thickness.py`, the layer stack from
bottom (substrate) to top (air) is:

1. Si (substrate)
2. SiO2 (3.3 nm)
3. Cu (10 nm)
4. IrMn (30 nm)
5. CoFe (10 nm)
6. Si (10 nm)
7. PMMA (variable, fitted ~1500-2500 nm)
8. Air (ambient)

## Creating Custom Materials

To create a new material file:

1. Copy an existing .mat file as a template
2. Update the header comments
3. Set the Cauchy parameters:
   - For constant refractive index: use n0 for real part, k0 for imaginary, set others to 0
   - For wavelength-dependent materials: use measured Cauchy dispersion parameters

Example:
```
# Material: Custom Material
# Cauchy parameters: n0, n1, n2, k0, k1, k2
# Format: n0, n1, n2, k0, k1, k2

1.500000, 0.001000, 0.000001, 0.000000, 0.000000, 0.000000
```

## Important Notes

- **Cauchy format**: Uses quasi-Cauchy approximation (n0,k0 only, others=0). Works for current GUI but physically inaccurate for metals.
- **Drude format**: Physically correct free-electron model for metals. Captures wavelength-dependent dispersion.
- **Drude+Lorentz**: Most accurate for metals by including interband transitions.
- **Constant format**: Simple n+ik, good approximation for narrow wavelength ranges.
- **For high-precision fitting**: Use wavelength-dependent optical data from built-in databases (elli.db.RII()) or tabulated data.
- The Drude model: ε(ω) = ε∞ - A/(ω² + iγω) where A = ωp²
- The Si layer in the stack (10 nm) is separate from the Si substrate.

## Dispersion Model Selection Guide

| Material Type | Best Model | When to Use |
|---------------|------------|-------------|
| Dielectrics (PMMA, SiO2) | Cauchy | Most cases, good for visible range |
| Semiconductors (Si) | Sellmeier | High accuracy across UV-VIS-NIR |
| Metals (Cu, IrMn, CoFe) | Drude | Mid-IR to NIR, simpler fitting |
| Metals (broad range) | Drude+Lorentz | Visible-NIR with interband effects |
| Any (narrow range) | Constant | Quick approximation, <50 nm range |
| Highest accuracy | Tabulated | Experimental data, critical applications |

## Testing

Run test scripts to verify materials work correctly:
```bash
cd /home/aramus/code/pyvaselli

# Test ConstantRefractiveIndex (all materials)
uv run python test_constant_mat.py

# Test Drude models (metals)
uv run python test_drude_mat.py

# Test simple Drude verification
uv run python test_simple_drude.py
```

## References

The material properties are based on the ellipsometry fitting script:
`~/PhD/traveling_wave/frequency_experiments/ellipsometer/fit_pmma_thickness.py`