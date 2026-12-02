"""
CSC109 project - Session 1 (Wed 2 Dec): load the thesis data and plot it.

Run from the project folder:
    python 00_load_and_plot.py
or, if your CSV is somewhere else:
    python 00_load_and_plot.py "C:/path/to/albania_inflation_dataset_fixed.csv"

What it does:
 1. Reads the CSV and finds the date column and the inflation column by name.
 2. Keeps 2011-2024 (the 168 months used in the thesis).
 3. Plots the raw inflation series with the thesis structural breaks marked.
 4. Plots the "prepared" series we will feed to the FFT later:
    mean removed + linear trend removed (detrended).
 5. Saves figures/inflation_plot.png and prints a short summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DEFAULT_CSV = HERE / "data" / "albania_inflation_dataset_fixed.csv"
OUT_PNG = HERE / "figures" / "inflation_plot.png"

# Structural breaks found in the thesis
BREAKS = {"Jul 2013": "2013-07-01", "Dec 2021": "2021-12-01", "Sep 2023": "2023-09-01"}


def find_column(columns, keywords):
    """Return the first column whose name contains any keyword (case-insensitive)."""
    for kw in keywords:
        for c in columns:
            if kw in c.lower():
                return c
    return None


def load_inflation(csv_path):
    df = pd.read_csv(csv_path)

    # 1) date column: named like 'date'/'month'/'time', otherwise the first column
    date_col = find_column(df.columns, ["date", "month", "time", "period"]) or df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    # 2) inflation column: a year-over-year inflation column if it exists...
    infl_col = find_column(df.columns, ["infl", "yoy", "y_o_y"])
    if infl_col is not None:
        series = df[infl_col].astype(float)
        name = infl_col
    else:
        # ...otherwise compute YoY % from a CPI index column: (CPI_t / CPI_{t-12} - 1) * 100
        cpi_col = find_column(df.columns, ["cpi"])
        if cpi_col is None:
            raise SystemExit(f"Could not find an inflation or CPI column. Columns are: {list(df.columns)}")
        series = (df[cpi_col] / df[cpi_col].shift(12) - 1) * 100
        name = f"YoY % from {cpi_col}"

    series = series.loc["2011-01-01":"2024-12-31"].dropna()
    return series, name


def detrend(x):
    """Remove the mean and the best-fit straight line, so the FFT sees only the wiggles."""
    t = np.arange(len(x))
    slope, intercept = np.polyfit(t, x, deg=1)   # least-squares line a*t + b
    return x - (slope * t + intercept)


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}\nCopy albania_inflation_dataset_fixed.csv into the data/ folder "
                         "or pass its path as an argument.")

    y, name = load_inflation(csv_path)
    x = y.to_numpy()
    x_detr = detrend(x)
    n = len(x)
    next_pow2 = 1 << (n - 1).bit_length()   # 168 -> 256

    # ---- summary printed in the terminal ----
    print(f"Series used:        {name}")
    print(f"Months:             {n}  ({y.index[0]:%b %Y} - {y.index[-1]:%b %Y})")
    print(f"Mean / min / max:   {x.mean():.2f}% / {x.min():.2f}% ({y.idxmin():%b %Y}) / {x.max():.2f}% ({y.idxmax():%b %Y})")
    print(f"FFT length:         {n} -> zero-padded to {next_pow2} (next power of 2)")
    print(f"Frequency step:     1/{n} cycles per month -> longest cycle we can see = {n} months")

    # ---- figure: raw (top) and detrended (bottom) ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    ax1.plot(y.index, x, color="#1f5fa8", lw=1.8)
    ax1.axhline(x.mean(), color="grey", ls=":", lw=1, label=f"mean = {x.mean():.2f}%")
    for label, d in BREAKS.items():
        ax1.axvline(pd.Timestamp(d), color="#c0392b", ls="--", lw=1)
        ax1.text(pd.Timestamp(d), ax1.get_ylim()[1], f" {label}", color="#c0392b", va="top", fontsize=9)
    ax1.set_title("Albania CPI inflation, year-over-year (2011-2024)")
    ax1.set_ylabel("Inflation (%)")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.3)

    ax2.plot(y.index, x_detr, color="#2e8b57", lw=1.5)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_title("Prepared for the FFT: mean and linear trend removed")
    ax2.set_ylabel("Deviation (pp)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved plot:         {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()

