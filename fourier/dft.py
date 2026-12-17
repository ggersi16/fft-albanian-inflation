"""
DFT and inverse DFT, written by hand (session 2).

Formula I'm implementing, for k = 0..N-1:
    X[k] = sum over n of  x[n] * exp(-2*pi*i*k*n / N)
Inverse:
    x[n] = 1/N * sum over k of  X[k] * exp(+2*pi*i*k*n / N)

dft_naive is the formula as two loops, dft_matrix does the same thing as W @ x.
Both are O(N^2), the matrix one is just faster because numpy does the loops.
"""
import cmath

import numpy as np


def dft_naive(x):
    x = list(x)
    N = len(x)
    X = []
    for k in range(N):
        total = 0j
        for n in range(N):
            angle = -2 * cmath.pi * k * n / N
            total += x[n] * cmath.exp(1j * angle)
        X.append(total)
    return np.array(X, dtype=complex)


def dft_matrix_W(N):
    # W[k, n] = exp(-2*pi*i*k*n/N), each row is one frequency
    n = np.arange(N)
    k = n.reshape(-1, 1)
    return np.exp(-2j * np.pi * k * n / N)


def dft_matrix(x):
    x = np.asarray(x, dtype=complex)
    return dft_matrix_W(len(x)) @ x


def idft(X):
    # same matrix but conjugated (sign flips), then divide by N
    X = np.asarray(X, dtype=complex)
    N = len(X)
    return np.conj(dft_matrix_W(N)) @ X / N
