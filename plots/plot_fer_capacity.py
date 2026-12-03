
"""
Compare LDPC frame error rate and AWGN channel capacity.

Reproduction of Figure 11 from the RBEF article.

SNR convention:
    SNR = signal power / noise variance.

Left axis:
    Frame Error Rate (FER).

Right axis:
    AWGN channel capacity and code rate.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.metrics import (
    awgn_capacity,
    awgn_snr_limit,
)

from plots.plot_fer_vs_snr import (
    load_results,
    create_label,
)


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "results" / "figures"


def plot_fer_capacity(
    filenames,
    output="fig11",
    show=False,
    shannon_limit=False,
):

    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
    })

    fig, ax1 = plt.subplots(figsize=(8, 5.5))

    # Secondary vertical axis
    ax2 = ax1.twinx()

    markers = ["o", "s", "^", "D"]

    all_snr = []
    rates = []

    # ========================================================
    # FER curves
    # ========================================================

    for i, filename in enumerate(filenames):

        df = load_results(filename)
        df = df.sort_values("snr_power_db")

        snr_db = df["snr_power_db"].to_numpy(dtype=float)
        fer = df["FER"].to_numpy(dtype=float)

        all_snr.extend(snr_db)

        rate = float(df["R"].iloc[0])
        rates.append(rate)

        ax1.plot(
            snr_db,
            fer,
            marker=markers[i % len(markers)],
            label=create_label(df),
        )

    # Ensure all codes have the same rate
    if not np.allclose(rates, rates[0]):
        raise ValueError(
            "All codes must have the same rate."
        )

    rate = rates[0]

    # ========================================================
    # AWGN capacity
    # ========================================================

    snr_limit = awgn_snr_limit(rate)

    snr_min = min(min(all_snr), snr_limit)
    snr_max = max(max(all_snr), snr_limit)

    snr_grid = np.linspace(
        snr_min,
        snr_max,
        1000,
    )

    capacity = awgn_capacity(snr_grid)

    ax2.plot(
        snr_grid,
        capacity,
        color="tab:green",
        linestyle="-",
        linewidth=2.0,
        label="AWGN capacity",
    )

    # ========================================================
    # Horizontal code rate line
    # ========================================================

    ax2.axhline(
        y=rate,
        color="tab:purple",
        linestyle="--",
        linewidth=1.5,
        label=f"Code rate R={rate:.2f}",
    )

    # Intersection between capacity and code rate
    ax2.scatter(
        snr_limit,
        rate,
        color="black",
        s=35,
        zorder=5,
    )

    # Optional Shannon limit
    if shannon_limit:

        ax1.axvline(
            x=snr_limit,
            color="black",
            linestyle=":",
            linewidth=1.5,
            label=f"AWGN limit: {snr_limit:.2f} dB",
        )

    # ========================================================
    # Axis configuration
    # ========================================================

    ax1.set_xlabel("SNR (dB)")

    ax1.set_ylabel(
        "Frame Error Rate (FER)"
    )

    ax2.set_ylabel(
        "Capacity (bits/channel use)",
        color="tab:green",
    )

    ax2.tick_params(
        axis="y",
        labelcolor="tab:green",
    )

    ax1.set_ylim(0, 1.05)

    ax2.set_ylim(
        0,
        1.1 * max(np.max(capacity), rate),
    )

    ax1.grid(
        True,
        linestyle="--",
        alpha=0.4,
    )

    # ========================================================
    # Combined legend
    # ========================================================

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
    )

    fig.tight_layout()

    # ========================================================
    # Save figures
    # ========================================================

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = FIGURES_DIR / f"{output}.png"
    pdf_path = FIGURES_DIR / f"{output}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    print(f"Code rate: {rate:.4f}")
    print(f"AWGN limit: {snr_limit:.6f} dB")

    print("\nFigures saved:")
    print(png_path)
    print(pdf_path)

    if show:
        plt.show()

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Plot FER and AWGN capacity."
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=[
            "fig09_R002_N2000.csv",
            "fig09_R002_N200000.csv",
        ],
    )

    parser.add_argument(
        "--output",
        default="fig11",
    )

    parser.add_argument(
        "--show",
        action="store_true",
    )

    parser.add_argument(
        "--shannon-limit",
        action="store_true",
    )

    args = parser.parse_args()

    plot_fer_capacity(
        filenames=args.files,
        output=args.output,
        show=args.show,
        shannon_limit=args.shannon_limit,
    )


if __name__ == "__main__":
    main()
