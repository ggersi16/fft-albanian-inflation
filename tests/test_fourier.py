# Tests: compare my functions with numpy.fft
# run with:  python -m pytest -v

import numpy as np
import pytest

from fourier.dft import dft_naive, dft_matrix, idft

# odd sizes too, and 168 because that's the length of the inflation series
SIZES = [1, 2, 7, 16, 100, 168, 256]
TOL = 1e-8


@pytest.mark.parametrize("N", SIZES)
def test_naive_matches_numpy(N):
    x = np.random.default_rng(N).normal(size=N)
    assert np.allclose(dft_naive(x), np.fft.fft(x), atol=TOL)


@pytest.mark.parametrize("N", SIZES)
def test_matrix_matches_numpy(N):
    x = np.random.default_rng(N).normal(size=N)
    assert np.allclose(dft_matrix(x), np.fft.fft(x), atol=TOL)


@pytest.mark.parametrize("N", SIZES)
def test_inverse_gets_signal_back(N):
    x = np.random.default_rng(N).normal(size=N)
    assert np.allclose(idft(dft_matrix(x)), x, atol=TOL)
    assert np.allclose(idft(np.fft.fft(x)), np.fft.ifft(np.fft.fft(x)), atol=TOL)


def test_pure_cosine_gives_two_spikes():
    # cosine with 3 full cycles in 32 points, so only k=3 and k=29 should be nonzero
    N, f = 32, 3
    x = np.cos(2 * np.pi * f * np.arange(N) / N)
    mag = np.abs(dft_matrix(x))
    assert set(np.flatnonzero(mag > 1e-6)) == {f, N - f}
    assert np.isclose(mag[f], N / 2)
