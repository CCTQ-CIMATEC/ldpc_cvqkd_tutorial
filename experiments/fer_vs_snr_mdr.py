
"""
MET-LDPC performance simulation with
multidimensional reconciliation (MDR).

SNR convention:
    SNR = signal variance / noise variance.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from src.matrix_utils import load_matrix, compute_syndrome
from src.mdr_matrices import MDRRotation
from src.mdr import generate_md_llrs
from src.metrics import awgn_capacity

from src.decoder_jax import (
    prepare_graph_jax,
    sum_product_decode_sparse_jax,
)


def simulate(H, snr_db_list, n_frames, max_iter, seed, d):

    M, N = H.shape
    rate = 1.0 - M / N

    if N % d != 0:
        raise ValueError(
            "Block length must be divisible by MDR dimension."
        )

    graph = prepare_graph_jax(H)
    A_list = MDRRotation(d).get_matrices()

    for i, snr_db in enumerate(snr_db_list):

        rng = np.random.default_rng(
            np.random.SeedSequence([seed, i])
        )

        total_bit_errors = 0
        total_frame_errors = 0
        total_channel_errors = 0
        total_success = 0
        total_iterations = 0
        total_log_loss = 0.0

        for frame in range(n_frames):

            # Multidimensional reconciliation
            bits, llrs = generate_md_llrs(
                n_bits=N,
                snr_db=snr_db,
                d=d,
                A_list=A_list,
                rng=rng,
            )

            # Hard decision before LDPC decoding
            hard_bits = (llrs < 0).astype(np.uint8)

            total_channel_errors += np.count_nonzero(
                bits != hard_bits
            )

            # Information estimate from channel LLRs
            signed_llrs = (
                1.0 - 2.0 * bits.astype(np.float64)
            ) * llrs

            total_log_loss += np.sum(
                np.logaddexp(0.0, -signed_llrs)
                / np.log(2.0)
            )

            # Target syndrome
            syndrome = compute_syndrome(H, bits)

            # Syndrome-based LDPC decoding
            b_hat, n_iter, success = (
                sum_product_decode_sparse_jax(
                    edge_rows=graph["edge_rows"],
                    edge_cols=graph["edge_cols"],
                    m=M,
                    n=N,
                    R=jnp.asarray(llrs, dtype=jnp.float32),
                    syndrome_target=jnp.asarray(
                        syndrome, dtype=jnp.uint8
                    ),
                    Imax=max_iter,
                )
            )

            b_hat = np.asarray(b_hat, dtype=np.uint8)

            # Error statistics
            bit_errors = np.count_nonzero(bits != b_hat)

            total_bit_errors += bit_errors
            total_frame_errors += int(bit_errors > 0)
            total_success += int(success)
            total_iterations += int(n_iter)

        total_bits = N * n_frames

        ber = total_bit_errors / total_bits
        fer = total_frame_errors / n_frames

        channel_ber = total_channel_errors / total_bits

        mi = 1.0 - total_log_loss / total_bits

        capacity = float(awgn_capacity(snr_db))

        success_rate = total_success / n_frames

        avg_iterations = total_iterations / n_frames

        result = {
            "R": rate,
            "N": N,
            "M": M,
            "channel": "MDR",
            "md_dimension": d,
            "snr_db": float(snr_db),
            "snr_power_db": float(snr_db),
            "snr_linear": float(10 ** (snr_db / 10)),
            "frames": n_frames,
            "bit_errors": total_bit_errors,
            "frame_errors": total_frame_errors,
            "channel_BER": channel_ber,
            "BER": ber,
            "FER": fer,
            "mutual_information": mi,
            "awgn_capacity": capacity,
            "mdr_efficiency": mi / capacity,
            "beta": rate / capacity,
            "avg_iterations": avg_iterations,
            "decode_success_rate": success_rate,
            "max_iter": max_iter,
            "seed": seed,
            "backend": "jax",
        }

        print(
            f"d={d} | "
            f"R={rate:.3f} | "
            f"N={N} | "
            f"SNR={snr_db:6.2f} dB | "
            f"MI={mi:.6f} | "
            f"BER={ber:.4e} | "
            f"FER={fer:.4e} | "
            f"Iterations={avg_iterations:.2f}",
            flush=True,
        )

        yield result


def main():

    parser = argparse.ArgumentParser(
        description="MDR and LDPC performance simulation."
    )

    parser.add_argument(
        "--matrix",
        default="H_MET_R002_N2000.npz",
    )

    parser.add_argument(
        "--dimension",
        type=int,
        choices=[2, 4, 8],
        default=8,
    )

    parser.add_argument(
        "--snr-db",
        nargs="+",
        type=float,
        default=[-18, -16, -14, -12, -10],
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=20,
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
        "--output",
        default=None,
    )

    args = parser.parse_args()

    if args.frames <= 0 or args.max_iter <= 0:
        parser.error("Frames and iterations must be positive.")

    H = load_matrix(args.matrix)

    print("=" * 65)
    print("MET-LDPC | MDR | Sum-Product")
    print("=" * 65)
    print("Matrix:", args.matrix)
    print("Shape:", H.shape)
    print("MDR dimension:", args.dimension)
    print("Frames per SNR:", args.frames)
    print("Maximum iterations:", args.max_iter)
    print("JAX devices:", jax.devices())
    print("=" * 65)

    root = Path(__file__).resolve().parents[1]

    output = (
        Path(args.output)
        if args.output
        else root / "results" / "csv" /
        (
            f"FER_MDR_d{args.dimension}_"
            f"{Path(args.matrix).stem}_jax.csv"
        )
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:

        writer = None

        for result in simulate(
            H,
            args.snr_db,
            args.frames,
            args.max_iter,
            args.seed,
            args.dimension,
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
