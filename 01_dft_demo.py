"""
Session 2 demo: my DFT and inverse DFT on the inflation series.

Detrends the series, pads 168 to 256, checks my DFTs against numpy,
times them and saves the spectrum plot to figures/dft_spectrum.png.

    python 01_dft_demo.py
"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
# file name starts with a number so a normal import doesn't work
session1 = importlib.import_module("00_load_and_plot")
from fourier.dft import dft_naive, dft_matrix, idft

OUT_PNG = HERE / "figures" / "dft_spectrum.png"


def time_it(func, x, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(x)
        best = min(best, time.perf_counter() - t0)
    return best * 1000  # ms


def main():
    y, _ = session1.load_inflation(session1.DEFAULT_CSV)
    x = session1.detrend(y.to_numpy())
    n = len(x)
    N = 1 << (n - 1).bit_length()  # next power of 2, 168 becomes 256
    x_pad = np.concatenate([x, np.zeros(N - n)])

    X_naive = dft_naive(x_pad)
    X_matrix = dft_matrix(x_pad)
    X_numpy = np.fft.fft(x_pad)
    x_back = idft(X_matrix).real

    print(f"Series: {n} months, padded to N = {N}\n")
    print("Max difference vs numpy:")
    print(f"  naive DFT    : {np.max(np.abs(X_naive - X_numpy)):.2e}")
    print(f"  matrix DFT   : {np.max(np.abs(X_matrix - X_numpy)):.2e}")
    print(f"  idft(dft(x)) : {np.max(np.abs(x_back - x_pad)):.2e}")

    print(f"\nTiming, N = {N} (best of 3):")
    t_naive = time_it(dft_naive, x_pad)
    t_matrix = time_it(dft_matrix, x_pad)
    t_numpy = time_it(np.fft.fft, x_pad, repeats=50)
    print(f"  naive DFT   : {t_naive:9.2f} ms")
    print(f"  matrix DFT  : {t_matrix:9.2f} ms")
    print(f"  numpy fft   : {t_numpy:9.3f} ms")

    # biggest peaks, skipping k=0 since the mean is ~0 after detrending
    half = N // 2
    mag = np.abs(X_matrix[:half + 1])
    top = np.argsort(mag[1:])[::-1][:3] + 1
    print("\nStrongest cycles:")
    for k in top:
        print(f"  k = {k:3d}   period = {N / k:6.1f} months   |X_k| = {mag[k]:.1f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7))

    k = np.arange(half + 1)
    ax1.stem(k, mag, basefmt=" ", markerfmt=".", linefmt="#1f5fa8")
    for kk in top:
        ax1.annotate(f"{N / kk:.0f} mo", (kk, mag[kk]), textcoords="offset points",
                     xytext=(4, 4), fontsize=9, color="#c0392b")
    ax1.set_xlim(0, 40)
    ax1.set_ylim(0, mag.max() * 1.15)
    ax1.set_title(f"Magnitude spectrum |X_k| of detrended inflation (my DFT, N = {N})")
    ax1.set_xlabel("frequency index k   (period = 256 / k months)")
    ax1.set_ylabel("|X_k|")
    ax1.grid(alpha=0.3)

    ax2.plot(y.index, x, color="#2e8b57", lw=2.5, label="original (detrended)")
    ax2.plot(y.index, x_back[:n], color="black", lw=1, ls="--", label="idft(dft(x))")
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.set_title("Inverse DFT gives the original series back")
    ax2.set_ylabel("Deviation (pp)")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"\nSaved {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
