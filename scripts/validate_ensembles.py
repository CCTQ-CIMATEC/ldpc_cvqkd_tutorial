
"""
Validate MET-LDPC ensemble specifications and their
compatibility with precomputed parity-check matrices.

No new matrices are generated.
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.sparse import load_npz


ROOT = Path(__file__).resolve().parents[1]

ENSEMBLE_DIR = ROOT / "data" / "ensembles"
MATRIX_DIR = ROOT / "data" / "matrices"


def degree_distribution(frac, degree):
    """Aggregate node fractions by total degree."""

    distribution = defaultdict(float)

    total_degrees = np.sum(degree, axis=1)

    for f, d in zip(frac, total_degrees):
        distribution[int(d)] += float(f)

    return dict(distribution)


def matrix_degree_distribution(degrees, N):
    """Calculate empirical fractions normalized by N."""

    values, counts = np.unique(
        degrees,
        return_counts=True,
    )

    return {
        int(d): float(c / N)
        for d, c in zip(values, counts)
    }


def compare_distributions(expected, observed):
    """Compare theoretical and empirical distributions."""

    degrees = sorted(
        set(expected) | set(observed)
    )

    expected_values = [
        expected.get(d, 0.0) for d in degrees
    ]

    observed_values = [
        observed.get(d, 0.0) for d in degrees
    ]

    return np.allclose(
        expected_values,
        observed_values,
        atol=1e-10,
        rtol=0,
    )


def validate_ensemble(path):

    with path.open() as f:
        ensemble = json.load(f)

    R = ensemble["rate"]

    vn_frac = np.asarray(
        ensemble["variable_nodes"]["frac"]
    )

    vn_degree = np.asarray(
        ensemble["variable_nodes"]["degree"]
    )

    cn_frac = np.asarray(
        ensemble["check_nodes"]["frac"]
    )

    cn_degree = np.asarray(
        ensemble["check_nodes"]["degree"]
    )

    print("\n" + "=" * 65)
    print("Ensemble:", path.stem)
    print("=" * 65)

    # ========================================================
    # Validate fractions and design rate
    # ========================================================

    np.testing.assert_allclose(
        vn_frac.sum(), 1.0,
        atol=1e-10, rtol=0,
    )

    design_rate = vn_frac.sum() - cn_frac.sum()

    np.testing.assert_allclose(
        design_rate, R,
        atol=1e-10, rtol=0,
    )

    print(f"Design rate: {design_rate:.6f}")

    # ========================================================
    # Validate edge-type balance
    # ========================================================

    vn_edges = vn_frac @ vn_degree
    cn_edges = cn_frac @ cn_degree

    np.testing.assert_allclose(
        vn_edges,
        cn_edges,
        atol=1e-10,
        rtol=0,
    )

    print("VN edge balance:", vn_edges)
    print("CN edge balance:", cn_edges)

    edges_per_node = vn_edges.sum()

    print(f"Edges per VN: {edges_per_node:.6f}")
    print("Ensemble consistency: PASSED")

    # ========================================================
    # Expected total-degree distributions
    # ========================================================

    expected_vn = degree_distribution(
        vn_frac, vn_degree
    )

    expected_cn = degree_distribution(
        cn_frac, cn_degree
    )

    # ========================================================
    # Validate precomputed matrices
    # ========================================================

    for filename in ensemble["candidate_matrices"]:

        H = load_npz(
            MATRIX_DIR / filename
        ).tocsr()

        H.sum_duplicates()
        H.eliminate_zeros()

        M, N = H.shape

        if not np.all(H.data == 1):
            raise ValueError(
                f"Non-binary matrix: {filename}"
            )

        vn_degrees = np.diff(
            H.tocsc().indptr
        )

        cn_degrees = np.diff(
            H.indptr
        )

        observed_vn = matrix_degree_distribution(
            vn_degrees, N
        )

        observed_cn = matrix_degree_distribution(
            cn_degrees, N
        )

        rate_ok = np.isclose(
            1 - M / N, R,
            atol=1e-10, rtol=0,
        )

        edges_ok = np.isclose(
            H.nnz,
            N * edges_per_node,
            atol=1e-8,
            rtol=0,
        )

        vn_ok = compare_distributions(
            expected_vn, observed_vn
        )

        cn_ok = compare_distributions(
            expected_cn, observed_cn
        )

        print(f"\nMatrix: {filename}")
        print(f"Shape: {H.shape}")
        print(f"Edges: {H.nnz}")

        print("Design rate:", "OK" if rate_ok else "FAIL")
        print("Edge count:", "OK" if edges_ok else "FAIL")
        print("VN distribution:", "OK" if vn_ok else "FAIL")
        print("CN distribution:", "OK" if cn_ok else "FAIL")

        if not all([rate_ok, edges_ok, vn_ok, cn_ok]):

            raise ValueError(
                f"Matrix validation failed: {filename}"
            )

    print("\nEnsemble and matrix checks passed.")


def main():

    paths = sorted(
        ENSEMBLE_DIR.glob("MET_R*.json")
    )

    if not paths:
        raise FileNotFoundError(
            "No ensemble specifications found."
        )

    for path in paths:
        validate_ensemble(path)

    print("\nAll ensemble and matrix validations passed.")


if __name__ == "__main__":
    main()
