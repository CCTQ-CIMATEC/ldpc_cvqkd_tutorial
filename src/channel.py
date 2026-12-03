
"""Functional communication channel models.

SNR convention:
    SNR = signal power / noise variance.

LLR convention:
    LLR = log(P(y|0) / P(y|1)).
"""

import numpy as np


def simulate_biawgn_channel(codeword, snr_db, a=1.0, seed=None):
    """
    Simulate a BI-AWGN channel with BPSK modulation.

    Convention:
        0 -> +a
        1 -> -a

    Returns
    -------
    received_signal : ndarray
        Received BPSK symbols.
    c_channel : ndarray
        Hard channel decisions.
    noise_variance : float
        Gaussian noise variance.
    """

    rng = np.random.default_rng(seed)

    codeword = np.asarray(codeword, dtype=int)

    symbols = a * (1.0 - 2.0 * codeword)

    power = np.mean(symbols**2)

    snr_linear = 10.0 ** (snr_db / 10.0)

    noise_variance = power / snr_linear

    noise = rng.normal(
        0.0,
        np.sqrt(noise_variance),
        size=symbols.shape,
    )

    received_signal = symbols + noise

    c_channel = received_signal < 0

    return received_signal, c_channel, noise_variance


def calculate_LLRs(received_signal, noise_variance, a=1.0):
    """
    Calculate channel LLRs from received BPSK symbols.

    LLR > 0 favors bit 0.
    LLR < 0 favors bit 1.
    """

    return (2.0 * a / noise_variance) * received_signal


def quantum_channel(N, sigmax2, sigmaz2, l=1):
    """Generate correlated normalized Gaussian vectors."""

    X = np.random.normal(0, sigmax2, N)
    Z = np.random.normal(0, sigmaz2, N)

    Y = l * X + Z

    x = X / np.linalg.norm(X)
    y = Y / np.linalg.norm(Y)
    z = Z / np.linalg.norm(Z)

    return x, y, z


def simulate_biawgn_llr(bits, snr_db, rng=None, dtype=np.float32):
    """
    Simulate a BI-AWGN channel and return channel LLRs.

    Uses physical SNR and the LLR convention log(P(y|0)/P(y|1)).
    """

    if rng is None:
        rng = np.random.default_rng()

    snr_linear = 10.0 ** (snr_db / 10.0)

    a = 1.0

    bits = np.asarray(bits, dtype=dtype)

    bpsk_symbols = (1.0 - 2.0 * bits) * a

    power = a**2

    noise_variance = power / snr_linear

    sigma = np.sqrt(noise_variance)

    noise = rng.normal(
        0.0,
        sigma,
        size=bits.shape,
    ).astype(dtype)

    received_signal = bpsk_symbols + noise

    llrs = calculate_LLRs(
        received_signal,
        noise_variance,
        a=a,
    )

    return llrs.astype(dtype)


__all__ = [
    "simulate_biawgn_channel",
    "calculate_LLRs",
    "quantum_channel",
    "simulate_biawgn_llr",
]
