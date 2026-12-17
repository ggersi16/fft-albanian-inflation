# Spectral Analysis of Albanian Inflation, DFT and FFT from scratch

CSC109 Advanced Programming and Algorithms (Dr. Carlo Ciulla), WBU, Gersi Hoti

The DFT and the Cooley-Tukey FFT are implemented in Python without using numpy.fft,
then checked against numpy.fft and timed (O(N^2) vs O(N log N)). They are applied to
monthly Albanian CPI inflation, 2011-2024: periodogram, reconstruction from a few
Fourier coefficients (1D version of k-space sampling) and Fourier terms in ARIMA.

## Setup

```
pip install -r requirements.txt
```

## Run

```
python 00_load_and_plot.py    # session 1: data and plot
python 01_dft_demo.py         # session 2: DFT and inverse DFT compared with numpy
python -m pytest -v           # tests
```

## Files

- `fourier/dft.py` - naive DFT, matrix DFT, inverse DFT
- `fourier/fft.py` - recursive and iterative FFT, inverse FFT, zero padding
- `fourier/spectral.py` - detrending, Hann window, periodogram, reconstruction
- `tests/` - tests against numpy.fft
- `benchmarks/` - timing for N = 2^4 to 2^16
- `data/` - monthly inflation dataset
- `figures/` - saved plots
