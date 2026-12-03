
"""
Generate metadata for precomputed LDPC parity-check matrices.

No new matrices are generated.
"""

import csv
import json
import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz


ROOT = Path(__file__).resolve().parents[1]

MATRIX_DIR = ROOT / "data" / "matrices"
ENSEMBLE_DIR = ROOT / "data" / "ensembles"


def calculate_sha256(path):
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(65536), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_ensemble_mapping():
    """Associate matrix filenames with ensemble specifications."""

    mapping = {}

    for path in sorted(ENSEMBLE_DIR.glob("MET_R*.json")):

        with path.open() as f:
            ensemble = json.load(f)

        for filename in ensemble["candidate_matrices"]:

            if filename in mapping:
                raise ValueError(
                    f"Duplicate ensemble association: {filename}"
                )

            mapping[filename] = path.name

    return mapping


def extract_metadata(path, ensemble_mapping):

    H = load_npz(path).tocsr()

    H.sum_duplicates()
    H.eliminate_zeros()

    if not np.all(H.data == 1):
        raise ValueError(f"Non-binary matrix: {path.name}")

    M, N = H.shape

    E = H.nnz

    vn_degrees = np.diff(H.tocsc().indptr)
    cn_degrees = np.diff(H.indptr)

    rate = 1.0 - M / N

    is_qc = "QC" in path.name

    match = re.search(r"_q(\d+)", path.stem)

    q = int(match.group(1)) if match else None

    return {
        "filename": path.name,
        "ensemble": ensemble_mapping.get(path.name, ""),
        "structure": "QC-MET-LDPC" if is_qc else "MET-LDPC",
        "N": N,
        "M": M,
        "design_K": N - M,
        "design_rate": round(rate, 8),
        "edges": E,
        "density": E / (M * N),
        "qc_factor": q,
        "vn_degree_min": int(vn_degrees.min()),
        "vn_degree_max": int(vn_degrees.max()),
        "vn_degree_mean": float(vn_degrees.mean()),
        "cn_degree_min": int(cn_degrees.min()),
        "cn_degree_max": int(cn_degrees.max()),
        "cn_degree_mean": float(cn_degrees.mean()),
        "degree_one_vns": int(np.count_nonzero(vn_degrees == 1)),
        "file_size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
    }


def main():

    ensemble_mapping = load_ensemble_mapping()

    matrices = sorted(MATRIX_DIR.glob("*.npz"))

    if not matrices:
        raise FileNotFoundError("No matrices found.")

    results = []

    for path in matrices:

        metadata = extract_metadata(
            path,
            ensemble_mapping,
        )

        results.append(metadata)

        print(
            f"{path.name} | "
            f"R={metadata['design_rate']:.2f} | "
            f"N={metadata['N']} | "
            f"E={metadata['edges']} | "
            f"SHA-256: {metadata['sha256'][:16]}..."
        )

    output = MATRIX_DIR / "metadata.csv"

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nMatrices cataloged: {len(results)}")
    print("Metadata saved to:", output)


if __name__ == "__main__":
    main()
