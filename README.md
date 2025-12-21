# PyQtGraph Data Fitting GUI

This application provides a graphical interface for loading data and performing curve fitting using PyQtGraph.

## Features

- Load CSV data files with X,Y columns
- Visualize data points
- Adjust fit parameters (amplitude, center, width, offset)
- Perform Gaussian curve fitting
- View fit results including R² value

## Requirements

- Python 3.6+
- PyQt5
- PyQtGraph
- NumPy
- SciPy

## Installation

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install PyQt5 pyqtgraph numpy scipy
```

## Usage

1. Run the application:
   ```bash
   source venv/bin/activate
   python fit_gui.py
   ```

2. Click "Load Data File" and select a CSV file with X,Y data

3. Adjust the fit parameters if needed:
   - Amplitude: Peak height
   - Center: X position of peak center
   - Width: Width of the peak
   - Offset: Vertical offset

4. Click "Perform Fit" to fit a Gaussian curve to your data

5. View the fit results and R² value

## Sample Data

A sample data file `sample_data.csv` is included with Gaussian-like data for testing.

## Customization

To use a different fitting function:
1. Modify the `gaussian()` method in the `FitGUI` class
2. Update the parameter names and default values in the `__init__` method
3. Adjust the results display in the `perform_fit()` method

## Screenshot

The application shows:
- Top: Plot area with data points (blue) and fit curve (red)
- Bottom: Controls for loading data, adjusting parameters, and viewing results
