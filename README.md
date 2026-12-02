# Spectral Analysis of Albanian Inflation — DFT and FFT from scratch

CSC109 Advanced Programming and Algorithms (Dr. Carlo Ciulla), WBU — Gersi Hoti

Build the Discrete Fourier Transform and the Cooley–Tukey FFT from scratch in Python,
verify them against `numpy.fft`, benchmark O(N²) vs O(N log N), and use them on monthly
Albanian CPI inflation (2011–2024): periodogram, reconstruction from a few coefficients
(1D k-space experiment) and Fourier-term ARIMA forecasting.

## Setup
```
pip install -r requirements.txt
```
Put `albania_inflation_dataset_fixed.csv` in `data/`.

## Run
```
python 00_load_and_plot.py      # session 1: data loaded + plotted -> figures/inflation_plot.png
```

## Structure
| Path | What |
|---|---|
| `fourier/dft.py` | naive + matrix DFT, inverse DFT |
| `fourier/fft.py` | recursive + iterative FFT, inverse FFT, zero-padding |
| `fourier/spectral.py` | detrend, Hann window, periodogram, top-K reconstruction |
| `tests/` | checks against `numpy.fft` |
| `benchmarks/` | timing for N = 2^4 … 2^16 |
| `notebooks/` | analysis notebooks |
| `data/` | thesis dataset |
| `figures/` | saved plots |
