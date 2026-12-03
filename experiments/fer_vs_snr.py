
"""
MET-LDPC performance simulation over a BI-AWGN channel.

This experiment uses precomputed parity-check matrices
and syndrome-based Sum-Product decoding.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from src.matrix_utils import load_matrix, compute_syndrome
from src.channel import simulate_biawgn_channel, calculate_LLRs

from src.decoder import bp_decode_syndrome
from src.decoder_jax import (
    prepare_graph_jax,
    sum_product_decode_sparse_jax,
)


def simulate(
    H,
    snr_db_list,
    n_frames,
    max_iter,
    seed,
    backend,
    snr_convention="physical",
):

    M, N = H.shape
    rate = 1.0 - M / N

    # Prepare the Tanner graph once
    if backend == "jax":
        graph = prepare_graph_jax(H)

    for i, snr_input_db in enumerate(snr_db_list):

        snr_db = float(snr_input_db)

        if snr_convention == "legacy":
            snr_db += 10.0 * np.log10(2.0)

        worker_seed = seed + i
        rng = np.random.default_rng(worker_seed)

        total_bit_errors = 0
        total_frame_errors = 0
        total_success = 0
        total_iterations = 0

        for frame in range(n_frames):

            # Generate random binary sequence
            bits = rng.integers(
                0, 2, size=N, dtype=np.uint8
            )

            # Compute target syndrome
            syndrome = compute_syndrome(H, bits)

            # BI-AWGN channel
            y, _, noise_variance = simulate_biawgn_channel(
                codeword=bits,
                snr_db=snr_db,
                a=1.0,
                seed=worker_seed + frame + 1,
            )

            # LLR convention: log(P(b=0|y)/P(b=1|y))
            llrs = calculate_LLRs(
                y,
                noise_variance,
                a=1.0,
            )

            # Syndrome-based decoding
            if backend == "jax":

                b_hat, n_iter, success = (
                    sum_product_decode_sparse_jax(
                        edge_rows=graph["edge_rows"],
                        edge_cols=graph["edge_cols"],
                        m=M,
                        n=N,
                        R=jnp.asarray(
                            llrs, dtype=jnp.float32
                        ),
                        syndrome_target=jnp.asarray(
                            syndrome, dtype=jnp.uint8
                        ),
                        Imax=max_iter,
                    )
                )

            else:

                b_hat, _, success, n_iter = (
                    bp_decode_syndrome(
                        H,
                        llrs,
                        syndrome,
                        max_iter=max_iter,
                    )
                )

            b_hat = np.asarray(b_hat, dtype=np.uint8)

            # Error statistics
            bit_errors = np.count_nonzero(bits != b_hat)

            total_bit_errors += bit_errors
            total_frame_errors += int(bit_errors > 0)
            total_success += int(success)
            total_iterations += int(n_iter)

        # Performance metrics
        ber = total_bit_errors / (N * n_frames)
        fer = total_frame_errors / n_frames
        success_rate = total_success / n_frames
        avg_iterations = total_iterations / n_frames

        # Physical signal-to-noise power ratio
        snr_power_db = snr_db

        result = {
            "R": rate,
            "N": N,
            "M": M,
            "snr_db": float(snr_db),
            "snr_input_db": float(snr_input_db),
            "snr_input_convention": snr_convention,
            "snr_power_db": float(snr_power_db),
            "snr_linear": float(10 ** (snr_db / 10)),
            "frames": n_frames,
            "bit_errors": total_bit_errors,
            "frame_errors": total_frame_errors,
            "BER": ber,
            "FER": fer,
            "avg_iterations": avg_iterations,
            "decode_success_rate": success_rate,
            "max_iter": max_iter,
            "seed": seed,
            "backend": backend,
        }

        print(
            f"R={rate:.3f} | "
            f"N={N} | "
            f"SNR={snr_db:7.2f} dB | "
            f"BER={ber:.4e} | "
            f"FER={fer:.4e} | "
            f"Iterations={avg_iterations:.2f} | "
            f"Success={success_rate:.3f}",
            flush=True,
        )

        yield result


def main():

    parser = argparse.ArgumentParser(
        description="MET-LDPC FER vs SNR simulation"
    )

    parser.add_argument(
        "--matrix",
        default="H_MET_R002_N2000.npz",
    )

    parser.add_argument(
        "--snr-db",
        nargs="+",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--snr-convention",
        choices=["physical", "legacy"],
        default="physical",
        help="Convention used for input SNR values.",
    )

    budget = parser.add_mutually_exclusive_group()

    budget.add_argument(
        "--frames",
        type=int,
    )

    budget.add_argument(
        "--target-bits",
        type=int,
    )

    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
    )

    parser.add_argument(
        "--backend",
        choices=["jax", "numpy"],
        default="jax",
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    if args.snr_db is None:

        if args.snr_convention == "legacy":
            args.snr_db = list(np.arange(-24, -7, 2))

        else:
            args.snr_db = list(np.arange(-21, -4, 2))

    H = load_matrix(args.matrix)

    M, N = H.shape

    if args.target_bits is not None:
        n_frames = math.ceil(args.target_bits / N)
    else:
        n_frames = args.frames if args.frames is not None else 20

    if n_frames <= 0 or args.max_iter <= 0:
        parser.error("Frames and iterations must be positive.")

    print("=" * 65)
    print("MET-LDPC | BI-AWGN | Sum-Product")
    print("=" * 65)
    print("Matrix:", args.matrix)
    print("Shape:", H.shape)
    print("Design rate:", 1 - M / N)
    print("Edges:", H.nnz)
    print("Frames per SNR:", n_frames)
    print("Maximum iterations:", args.max_iter)
    print("Backend:", args.backend)
    print("Input SNR convention:", args.snr_convention)
    print("Output SNR convention: physical")

    if args.backend == "jax":
        print("JAX devices:", jax.devices())

    print("=" * 65)

    root = Path(__file__).resolve().parents[1]

    output = (
        Path(args.output)
        if args.output
        else root / "results" / "csv" /
        f"FER_{Path(args.matrix).stem}_{args.backend}.csv"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:

        writer = None

        for result in simulate(
            H,
            args.snr_db,
            n_frames,
            args.max_iter,
            args.seed,
            args.backend,
            args.snr_convention,
        ):

            result["matrix"] = Path(args.matrix).name

            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=result.keys()
                )
                writer.writeheader()

            writer.writerow(result)
            f.flush()

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
