"""Sparse syndrome-based LDPC Sum-Product decoder."""

import numpy as np


def bp_decode_syndrome(H, llr_channel, syndrome, max_iter=100, clip=20.0):
    """
    Syndrome-driven Belief Propagation decoder using sparse edge lists.

    This decoder operates on a sparse parity-check matrix and targets a
    specific syndrome vector. When the target syndrome is zero, this is
    standard codeword decoding. Non-zero target syndromes enable coset-based
    decoding used in information reconciliation.

    The algorithm uses preprocessed edge-index lists for O(E) per-iteration
    complexity. Node updates are performed sequentially (not vectorized),
    making this suitable for moderate-size matrices in CPU-bound scenarios.

    Parameters
    ----------
    H : scipy.sparse matrix, shape (M, N)
        Parity-check matrix (CSR or any scipy sparse format).
    llr_channel : np.ndarray, shape (N,)
        Channel Log-Likelihood Ratios.
    syndrome : np.ndarray, shape (M,), dtype uint8
        Target syndrome vector. The decoder searches for ``c_hat`` such that
        ``H @ c_hat == syndrome (mod 2)``.
    max_iter : int
        Maximum number of decoding iterations.
    clip : float
        Clipping limit for LLR magnitudes.

    Returns
    -------
    b_hat : np.ndarray, shape (N,), dtype uint8
        Hard-decision estimate of the codeword.
    llr_post : np.ndarray, shape (N,)
        A-posteriori LLRs after the final iteration.
    converged : bool
        ``True`` if the decoded syndrome matched the target.
    n_iter : int
        Number of iterations actually executed.
    """
    H = H.tocsr()
    rows, cols = H.nonzero()
    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)

    m, n = H.shape
    E = len(rows)

    check_edges = [[] for _ in range(m)]
    var_edges = [[] for _ in range(n)]

    for e, (i, j) in enumerate(zip(rows, cols)):
        check_edges[i].append(e)
        var_edges[j].append(e)

    # mensagens por aresta
    msg_v_to_c = np.zeros(E, dtype=float)
    msg_c_to_v = np.zeros(E, dtype=float)

    # inicialização
    for e in range(E):
        j = cols[e]
        msg_v_to_c[e] = llr_channel[j]

    llr_post = np.zeros(n, dtype=float)
    b_hat = np.zeros(n, dtype=np.uint8)

    for it in range(max_iter):
        # ---------------------------------
        # Check update
        # ---------------------------------
        for i in range(m):
            edges_i = check_edges[i]
            if not edges_i:
                continue

            tanhs = np.empty(len(edges_i), dtype=float)
            for k, e in enumerate(edges_i):
                x = np.clip(msg_v_to_c[e], -clip, clip)
                tanhs[k] = np.tanh(x / 2.0)

            total_sign = -1.0 if syndrome[i] else 1.0

            for k, e in enumerate(edges_i):
                prod = total_sign
                for kk, val in enumerate(tanhs):
                    if kk != k:
                        prod *= val

                prod = np.clip(prod, -0.999999, 0.999999)
                msg_c_to_v[e] = 2.0 * np.arctanh(prod)

        # ---------------------------------
        # Variable update
        # ---------------------------------
        for j in range(n):
            edges_j = var_edges[j]
            if not edges_j:
                llr_post[j] = llr_channel[j]
                continue

            total = llr_channel[j]
            for e in edges_j:
                total += msg_c_to_v[e]

            llr_post[j] = total

            for e in edges_j:
                msg_v_to_c[e] = total - msg_c_to_v[e]

        # clipping opcional
        np.clip(msg_v_to_c, -clip, clip, out=msg_v_to_c)
        np.clip(llr_post, -clip, clip, out=llr_post)

        # ---------------------------------
        # Hard decision
        # ---------------------------------
        b_hat = (llr_post < 0).astype(np.uint8)

        # ---------------------------------
        # Syndrome check
        # ---------------------------------
        s_hat = np.asarray((H.dot(b_hat) % 2)).ravel().astype(np.uint8)

        if np.array_equal(s_hat, syndrome):
            return b_hat, llr_post, True, it + 1

    return b_hat, llr_post, False, max_iter       


