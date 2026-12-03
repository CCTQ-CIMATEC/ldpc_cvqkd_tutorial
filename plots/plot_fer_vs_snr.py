
"""
Plot LDPC performance curves from simulation CSV files.

Supported metrics:
    - Frame Error Rate (FER)
    - Bit Error Rate (BER)
    - Average number of decoding iterations
    - Decoder convergence rate

Supports comparisons between different code rates,
block lengths, and quasi-cyclic structures.

Optional theoretical limits:
    - AWGN channel capacity
    - BI-AWGN channel capacity
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.metrics import (
    awgn_snr_limit,
    biawgn_snr_limit,
)


ROOT = Path(__file__).resolve().parents[1]

CSV_DIR = ROOT / "results" / "csv"
FIGURES_DIR = ROOT / "results" / "figures"


METRIC_LABELS = {
    "FER": "Frame Error Rate (FER)",
    "BER": "Bit Error Rate (BER)",
    "avg_iterations": "Average number of iterations",
    "decode_success_rate": "Decoder convergence rate",
    "channel_BER": "BER before decoding",
    "mutual_information": "Mutual information (bits)",
    "awgn_capacity": "AWGN capacity (bits/channel use)",
    "mdr_efficiency": "MDR efficiency",
    "beta": "Reconciliation efficiency",
}


def load_results(filename):
    """Load simulation results from a CSV file."""

    path = Path(filename)

    if not path.is_file():
        path = CSV_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Results file not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Empty results file: {path}")

    return df


def create_label(df):
    """Generate a legend label from simulation parameters."""

    rate = float(df["R"].iloc[0])
    N = int(df["N"].iloc[0])
    matrix = str(df["matrix"].iloc[0])

    code_type = "MET-LDPC"

    if "QC" in matrix:
        code_type = "QC-MET-LDPC"

    label = f"{code_type}, R={rate:.2f}, N={N}"

    if "QC" in matrix:
        match = re.search(r"_q(\d+)", matrix)

        if match:
            label += f", q={match.group(1)}"

    if "md_dimension" in df.columns:
        d = int(df["md_dimension"].iloc[0])
        label += f", MDR d={d}"
    else:
        label += ", BI-AWGN"

    return label

def plot_results(
    filenames,
    metric="FER",
    scale="linear",
    snr_column="snr_power_db",
    output=None,
    show=False,
    shannon_limit=None,
):
    """Plot one or more LDPC performance curves."""

    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "figure.dpi": 120,
    })

    fig, ax = plt.subplots(figsize=(8, 5.5))

    markers = ["o", "s", "^", "D", "v", "P", "X"]

    plotted_limits = set()

    # ========================================================
    # Plot simulation curves
    # ========================================================

    for i, filename in enumerate(filenames):

        df = load_results(filename)
        df = df.sort_values(snr_column)

        x = df[snr_column].to_numpy(dtype=float)
        y = df[metric].to_numpy(dtype=float)

        label = create_label(df)

        # Handle zero-valued points on logarithmic scale
        if scale == "log":

            zero_count = np.count_nonzero(y == 0)

            if zero_count:
                print(
                    f"{filename}: {zero_count} zero-valued "
                    "points omitted from logarithmic plot."
                )

            y = np.where(y > 0, y, np.nan)

        line, = ax.plot(
            x,
            y,
            marker=markers[i % len(markers)],
            label=label,
        )

        # ====================================================
        # Theoretical channel capacity limits
        # ====================================================

        if shannon_limit is not None:

            rate = float(df["R"].iloc[0])

            if rate not in plotted_limits:

                if shannon_limit == "awgn":

                    snr_limit = awgn_snr_limit(rate)

                else:

                    snr_limit = biawgn_snr_limit(rate)

                # Convert physical SNR to simulator convention
                if snr_column == "snr_db":

                    offset = float(
                        df["snr_power_db"].iloc[0]
                        - df["snr_db"].iloc[0]
                    )

                    snr_limit -= offset

                ax.axvline(
                    x=snr_limit,
                    color=line.get_color(),
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.8,
                    label=(
                        f"{shannon_limit.upper()} limit, "
                        f"R={rate:.2f}"
                    ),
                )

                plotted_limits.add(rate)

                print(
                    f"R={rate:.2f} | "
                    f"Theoretical limit: {snr_limit:.4f} dB"
                )

    # ========================================================
    # Axis configuration
    # ========================================================

    if snr_column == "snr_power_db":

        ax.set_xlabel("Signal-to-noise power ratio (dB)")

    else:

        ax.set_xlabel("SNR (dB)")

    ax.set_ylabel(METRIC_LABELS[metric])

    ax.set_yscale(scale)

    if metric in ("FER", "BER", "decode_success_rate"):

        if scale == "linear":

            ax.set_ylim(0, 1.05)

        else:

            ax.set_ylim(top=1.05)

    ax.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.4,
    )

    ax.legend(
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

    if output is None:

        if len(filenames) == 1:

            name = Path(filenames[0]).stem

            output = f"{name}_{metric}_{scale}"

        else:

            output = f"{metric}_comparison_{scale}"

        if shannon_limit is not None:

            output += f"_{shannon_limit}_limit"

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

    print("\nFigures saved:")
    print(png_path)
    print(pdf_path)

    if show:

        plt.show()

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Plot LDPC simulation results."
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=["FER_H_MET_R002_N2000_jax.csv"],
        help="CSV files containing simulation results.",
    )

    parser.add_argument(
        "--metric",
        choices=list(METRIC_LABELS.keys()),
        default="FER",
    )

    parser.add_argument(
        "--scale",
        choices=["linear", "log"],
        default="linear",
    )

    parser.add_argument(
        "--snr-column",
        choices=["snr_db", "snr_power_db"],
        default="snr_power_db",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output filename without extension.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the generated figure.",
    )

    parser.add_argument(
        "--shannon-limit",
        nargs="?",
        const="awgn",
        choices=["awgn", "biawgn"],
        default=None,
        help="Display theoretical channel capacity limits.",
    )

    args = parser.parse_args()

    plot_results(
        filenames=args.files,
        metric=args.metric,
        scale=args.scale,
        snr_column=args.snr_column,
        output=args.output,
        show=args.show,
        shannon_limit=args.shannon_limit,
    )


if __name__ == "__main__":
    main()
