
"""
LDPC parity-check matrix utilities.

This module provides basic functions for loading precomputed
parity-check matrices, computing syndromes, and obtaining
matrix parameters.
"""

from pathlib import Path

import numpy as np
import scipy.sparse as sp


# Default directory containing parity-check matrices
MATRICES_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "matrices"
)


def load_matrix(filename):
    """
    Load a precomputed sparse parity-check matrix.

    Parameters
    ----------
    filename : str or Path
        Matrix filename or absolute path.

    Returns
    -------
    H : scipy.sparse.csr_matrix
        Sparse parity-check matrix.
    """

    path = MATRICES_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Matrix not found: {path}")

    H = sp.load_npz(path).tocsr()

    return H


def compute_syndrome(H, x):
    """
    Compute the syndrome over GF(2).

    Parameters
    ----------
    H : scipy.sparse.csr_matrix
        Parity-check matrix.

    x : numpy.ndarray
        Binary vector of length N.

    Returns
    -------
    syndrome : numpy.ndarray
        Binary syndrome vector of length M.
    """

    x = np.asarray(x, dtype=np.int64)

    if x.shape != (H.shape[1],):
        raise ValueError("Invalid input vector dimensions.")

    return np.asarray(H @ x).ravel() % 2


def matrix_info(H):
    """
    Return the main parameters of a parity-check matrix.
    """

    M, N = H.shape

    return {
        "M": M,
        "N": N,
        "design_rate": 1 - M / N,
        "nonzero_elements": H.nnz,
        "density": H.nnz / (M * N),
    }
