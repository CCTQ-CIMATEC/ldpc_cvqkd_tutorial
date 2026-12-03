"""Sparse LDPC Sum-Product decoder using JAX."""

import jax.numpy as jnp
from jax import lax, jit
from functools import partial


def prepare_graph_jax(H):
    """
    Extract the Tanner graph edge structure from a sparse
    parity-check matrix and convert it to JAX arrays.
    """

    H = H.tocsr()
    H.sort_indices()

    m, n = H.shape
    rows, cols = H.nonzero()

    return {
        "m": m,
        "n": n,
        "E": len(rows),
        "edge_rows": jnp.asarray(rows, dtype=jnp.int32),
        "edge_cols": jnp.asarray(cols, dtype=jnp.int32),
    }


def segment_sum(data, segment_ids, num_segments):
    """Compute segment-wise sums using JAX scatter-add."""

    out = jnp.zeros((num_segments,), dtype=data.dtype)

    return out.at[segment_ids].add(data)


def sparse_syndrome_from_bits_jax(m, edge_rows, edge_cols, bits):
    """Compute a binary syndrome from sparse edge lists."""

    contrib = bits[edge_cols].astype(jnp.int32)
    syndrome = segment_sum(contrib, edge_rows, m)

    return jnp.mod(syndrome, 2).astype(jnp.uint8)



@partial(jit, static_argnames=("m", "n", "Imax"))
def sum_product_decode_sparse_jax(
    edge_rows,
    edge_cols,
    m,
    n,
    R,
    syndrome_target,
    Imax=50,
):
    """
    Sum-Product esparso por arestas em JAX/GPU.

    Parâmetros
    ----------
    edge_rows : jnp.ndarray shape (E,)
        Índice do check para cada aresta.
    edge_cols : jnp.ndarray shape (E,)
        Índice da variável para cada aresta.
    m : int
        Número de checks.
    n : int
        Número de variáveis.
    R : jnp.ndarray shape (n,)
        LLRs do canal.
    syndrome_target : jnp.ndarray shape (m,)
        Síndrome alvo.
    Imax : int
        Número máximo de iterações.

    Retorna
    -------
    x_hat : jnp.ndarray shape (n,)
    it_f : jnp.int32
    success : bool
    """
    dtype = R.dtype
    EPS = jnp.asarray(1.0 - 1e-7, dtype=dtype)
    TINY = jnp.asarray(1e-30, dtype=dtype)

    syndrome_sign = 1.0 - 2.0 * syndrome_target.astype(dtype)   # 0 -> +1, 1 -> -1

    # Inicialização
    L_V2C0 = R[edge_cols]
    L_C2V0 = jnp.zeros_like(L_V2C0)
    x_hat0 = jnp.zeros((n,), dtype=jnp.uint8)
    it0 = jnp.int32(0)
    done0 = jnp.bool_(False)

    state0 = (L_V2C0, L_C2V0, x_hat0, it0, done0)

    def cond_fn(state):
        _, _, _, it, done = state
        return jnp.logical_and(it < Imax, jnp.logical_not(done))

    def body_fn(state):
        L_V2C, _, _, it, _ = state

        # =====================================================
        # Check -> Variable
        # =====================================================
        vals = jnp.tanh(0.5 * L_V2C)
        vals = jnp.clip(vals, -EPS, EPS)

        is_zero = jnp.abs(vals) < TINY
        abs_vals = jnp.abs(vals)
        safe_abs_vals = jnp.where(is_zero, 1.0, abs_vals)

        # Produto dos não-zeros por check:
        # prod_nonzero = exp(sum(log(abs(vals_nonzero))))
        log_abs = jnp.log(safe_abs_vals)
        row_log_sum = segment_sum(log_abs, edge_rows, m)
        row_prod_nonzero = jnp.exp(row_log_sum)

        # Contagem de zeros por check
        zero_count = segment_sum(is_zero.astype(jnp.int32), edge_rows, m)

        # Sinal do produto dos não-zeros por check
        neg_count = segment_sum((vals < 0).astype(jnp.int32), edge_rows, m)
        sign_from_vals = 1.0 - 2.0 * jnp.mod(neg_count, 2).astype(dtype)
        row_sign_nonzero = syndrome_sign * sign_from_vals

        row_prod_nonzero_e = row_prod_nonzero[edge_rows]
        row_sign_nonzero_e = row_sign_nonzero[edge_rows]
        zero_count_e = zero_count[edge_rows]

        excl_no_zero = row_sign_nonzero_e * row_prod_nonzero_e / vals
        excl_one_zero = jnp.where(
            is_zero,
            row_sign_nonzero_e * row_prod_nonzero_e,
            0.0
        )
        excl_many_zero = jnp.zeros_like(vals)

        excl = jnp.where(
            zero_count_e > 1,
            excl_many_zero,
            jnp.where(zero_count_e == 1, excl_one_zero, excl_no_zero)
        )

        excl = jnp.clip(excl, -EPS, EPS)
        L_C2V = 2.0 * jnp.arctanh(excl)

        # =====================================================
        # Variable -> Check
        # =====================================================
        col_sum = segment_sum(L_C2V, edge_cols, n)
        llr_total = R + col_sum
        L_V2C = llr_total[edge_cols] - L_C2V

        # =====================================================
        # Hard decision
        # =====================================================
        x_hat = (llr_total <= 0.0).astype(jnp.uint8)

        # =====================================================
        # Teste da síndrome alvo
        # =====================================================
        s_hat = sparse_syndrome_from_bits_jax(m, edge_rows, edge_cols, x_hat)
        done = jnp.all(s_hat == syndrome_target)

        return (L_V2C, L_C2V, x_hat, it + 1, done)

    L_V2C_f, L_C2V_f, x_hat_f, it_f, done_f = lax.while_loop(cond_fn, body_fn, state0)
    return x_hat_f, it_f, done_f
