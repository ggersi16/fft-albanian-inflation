"""
Session 1: load the thesis dataset and plot the inflation series.

    python 00_load_and_plot.py
    python 00_load_and_plot.py "C:/path/to/albania_inflation_dataset_fixed.csv"

Uses 2011-2024 (168 months, same as the thesis). Top plot is the raw series with
the structural breaks, bottom is the detrended version that goes into the DFT/FFT.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DEFAULT_CSV = HERE / "data" / "albania_inflation_dataset_fixed.csv"
OUT_PNG = HERE / "figures" / "inflation_plot.png"

# breaks from the thesis
BREAKS = {"Jul 2013": "2013-07-01", "Dec 2021": "2021-12-01", "Sep 2023": "2023-09-01"}


def find_column(columns, keywords):
    for kw in keywords:
        for c in columns:
            if kw in c.lower():
                return c
    return None


def load_inflation(csv_path):
    df = pd.read_csv(csv_path)

    date_col = find_column(df.columns, ["date", "month", "time", "period"]) or df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    infl_col = find_column(df.columns, ["infl", "yoy", "y_o_y"])
    if infl_col is not None:
        series = df[infl_col].astype(float)
        name = infl_col
    else:
        # no inflation column, so compute YoY % from the CPI index
        cpi_col = find_column(df.columns, ["cpi"])
        if cpi_col is None:
            raise SystemExit(f"Could not find an inflation or CPI column. Columns are: {list(df.columns)}")
        series = (df[cpi_col] / df[cpi_col].shift(12) - 1) * 100
        name = f"YoY % from {cpi_col}"

    series = series.loc["2011-01-01":"2024-12-31"].dropna()
    return series, name


def detrend(x):
    # subtract the least squares line (this also removes the mean)
    t = np.arange(len(x))
    slope, intercept = np.polyfit(t, x, deg=1)
    return x - (slope * t + intercept)


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}\nPut albania_inflation_dataset_fixed.csv in data/ "
                         "or pass the path as an argument.")

    y, name = load_inflation(csv_path)
    x = y.to_numpy()
    x_detr = detrend(x)
    n = len(x)
    next_pow2 = 1 << (n - 1).bit_length()

    print(f"Series used:        {name}")
    print(f"Months:             {n}  ({y.index[0]:%b %Y} - {y.index[-1]:%b %Y})")
    print(f"Mean / min / max:   {x.mean():.2f}% / {x.min():.2f}% ({y.idxmin():%b %Y}) / {x.max():.2f}% ({y.idxmax():%b %Y})")
    print(f"FFT length:         {n}, padded to {next_pow2}")
    print(f"Frequency step:     1/{n} cycles per month, so the longest cycle is {n} months")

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
    ax2.set_title("Detrended (mean and linear trend removed)")
    ax2.set_ylabel("Deviation (pp)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved plot:         {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
