
"""
Performance and information-theoretic metrics for LDPC codes.

SNR convention:
    SNR = signal power / noise variance.

All SNR arguments expressed in dB follow this convention.

Channel capacities are expressed in bits per real channel use.
"""

import numpy as np

from scipy.optimize import brentq
from numpy.polynomial.hermite import hermgauss


# ============================================================
# Error rates
# ============================================================

def bit_error_rate(bits, decoded_bits):
    """Compute the bit error rate (BER)."""

    bits = np.asarray(bits)
    decoded_bits = np.asarray(decoded_bits)

    if bits.shape != decoded_bits.shape or bits.size == 0:
        raise ValueError("Invalid input dimensions.")

    return float(np.mean(bits != decoded_bits))


def frame_error_rate(bits, decoded_bits):
    """
    Compute the frame error rate (FER).

    Input shape:
        (number_of_frames, block_length)
    """

    bits = np.atleast_2d(bits)
    decoded_bits = np.atleast_2d(decoded_bits)

    if bits.shape != decoded_bits.shape or bits.size == 0:
        raise ValueError("Invalid input dimensions.")

    frame_errors = np.any(bits != decoded_bits, axis=1)

    return float(np.mean(frame_errors))


# ============================================================
# Mutual information from LLRs
# ============================================================

def mutual_information_from_llrs(bits, llrs):
    """
    Estimate mutual information from matched channel LLRs.

    LLR convention:
        L = log(P(y|0) / P(y|1))

    BPSK convention:
        bit 0 -> +1
        bit 1 -> -1
    """

    bits = np.asarray(bits, dtype=np.uint8).ravel()
    llrs = np.asarray(llrs, dtype=np.float64).ravel()

    if bits.size != llrs.size or bits.size == 0:
        raise ValueError(
            "Bits and LLRs must have the same nonzero size."
        )

    x = 1.0 - 2.0 * bits.astype(np.float64)

    signed_llr = x * llrs

    values = (
        np.logaddexp(0.0, -signed_llr)
        / np.log(2.0)
    )

    mutual_information = 1.0 - np.mean(values)

    return float(
        np.clip(mutual_information, 0.0, 1.0)
    )


# ============================================================
# AWGN channel capacity
# ============================================================

def awgn_capacity(snr_db):
    """
    Capacity of the real AWGN channel with Gaussian input.

    Returns capacity in bits per real channel use.
    """

    snr_db = np.asarray(snr_db, dtype=np.float64)

    snr_linear = 10.0 ** (snr_db / 10.0)

    return 0.5 * np.log1p(snr_linear) / np.log(2.0)


# ============================================================
# Binary-input AWGN channel capacity
# ============================================================

# Gauss-Hermite quadrature nodes and weights
_GH_NODES, _GH_WEIGHTS = hermgauss(64)


def biawgn_capacity(snr_db):
    """
    Capacity of the BI-AWGN channel with equiprobable
    BPSK input and soft information at the receiver.

    Uses Gauss-Hermite numerical quadrature.
    """

    snr_db = np.asarray(snr_db, dtype=np.float64)

    gamma = 10.0 ** (snr_db / 10.0)

    gamma = gamma[..., None]

    signed_llr = (
        2.0 * gamma
        + np.sqrt(8.0 * gamma) * _GH_NODES
    )

    integrand = (
        np.logaddexp(0.0, -signed_llr)
        / np.log(2.0)
    )

    expectation = (
        np.sum(_GH_WEIGHTS * integrand, axis=-1)
        / np.sqrt(np.pi)
    )

    capacity = 1.0 - expectation

    return np.clip(capacity, 0.0, 1.0)


# ============================================================
# Theoretical SNR limits
# ============================================================

def awgn_snr_limit(rate):
    """
    Minimum theoretical SNR in dB for a given code rate
    over a real AWGN channel with Gaussian input.
    """

    if rate <= 0:
        raise ValueError("Code rate must be positive.")

    snr_linear = np.expm1(
        2.0 * rate * np.log(2.0)
    )

    return float(10.0 * np.log10(snr_linear))


def biawgn_snr_limit(rate):
    """
    Minimum theoretical SNR in dB for a given code rate
    over a BI-AWGN channel.
    """

    if not 0 < rate < 1:
        raise ValueError("Code rate must be between 0 and 1.")

    return brentq(
        lambda snr_db: biawgn_capacity(snr_db) - rate,
        -80.0,
        30.0,
        xtol=1e-10,
    )


# ============================================================
# Reconciliation efficiency
# ============================================================

def reconciliation_efficiency(rate, information):
    """
    Compute reconciliation efficiency:

        beta = R / I

    The rate and information must use compatible units
    and refer to the same reconciliation model.
    """

    information = np.asarray(
        information,
        dtype=np.float64,
    )

    if np.any(information <= 0):
        raise ValueError("Information must be positive.")

    return rate / information
