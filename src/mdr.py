import numpy as np

def generate_md_llrs(
    n_bits,
    snr_db,
    d,
    A_list,
    rng,
):
    """
    Gera os bits regulares de Bob e os respectivos LLRs.

    A MDR é aplicada somente aos bits classificados como
    regulares. Bits punctured e shortened são adicionados
    posteriormente ao vetor completo do código.
    """

    if n_bits % d != 0:
        raise ValueError(
            f"n_bits={n_bits} precisa ser múltiplo "
            f"de d={d}."
        )

    snr_linear = 10.0 ** (
        snr_db / 10.0
    )

    sigma_x = 1.0

    # Mantida a convenção do seu script original:
    #
    # sigma_z² = 1/SNR
    sigma_z = np.sqrt(
        1.0 / snr_linear
    )

    sigma_z_squared = (
        sigma_z**2
    )

    # ========================================================
    # Variáveis correlacionadas
    # ========================================================

    X = rng.normal(
        loc=0.0,
        scale=sigma_x,
        size=n_bits,
    )

    Z = rng.normal(
        loc=0.0,
        scale=sigma_z,
        size=n_bits,
    )

    Y = X + Z

    # ========================================================
    # Bits escolhidos por Bob
    # ========================================================

    b_regular = rng.integers(
        low=0,
        high=2,
        size=n_bits,
        dtype=np.uint8,
    )

    # ========================================================
    # Agrupamento em blocos de dimensão d
    # ========================================================

    Xmd = X.reshape(
        -1,
        d,
    )

    Ymd = Y.reshape(
        -1,
        d,
    )

    bmd = b_regular.reshape(
        -1,
        d,
    )

    # bit 0 -> +1/sqrt(d)
    # bit 1 -> -1/sqrt(d)

    umd = (
        1.0
        - 2.0
        * bmd.astype(np.float64)
    ) / np.sqrt(d)

    # ========================================================
    # Normalização
    # ========================================================

    x_norm = np.linalg.norm(
        Xmd,
        axis=1,
        keepdims=True,
    )

    y_norm = np.linalg.norm(
        Ymd,
        axis=1,
        keepdims=True,
    )

    # Proteção numérica
    epsilon = np.finfo(
        np.float64
    ).eps

    x_norm = np.maximum(
        x_norm,
        epsilon,
    )

    y_norm = np.maximum(
        y_norm,
        epsilon,
    )

    xhat = (
        Xmd / x_norm
    )

    yhat = (
        Ymd / y_norm
    )

    # ========================================================
    # Cálculo dos coeficientes alpha
    # ========================================================

    Ay = np.einsum(
        "aij,bj->bai",
        A_list,
        yhat,
    )

    alpha = np.einsum(
        "bai,bi->ba",
        Ay,
        umd,
    )

    # ========================================================
    # Reconciliação multidimensional
    # ========================================================

    v_regular = np.einsum(
        "ba,aij,bj->bi",
        alpha,
        A_list,
        xhat,
    )

    # ========================================================
    # SNR virtual
    # ========================================================

    snr_virtual = (
        x_norm
        * y_norm
        / (
            np.sqrt(d)
            * sigma_z_squared
        )
    )

    # ========================================================
    # LLRs regulares
    # ========================================================

    llrs_md = (
        2.0
        * snr_virtual
        * v_regular
    )

    llr_regular = llrs_md.reshape(
        -1
    )

    return (
        b_regular,
        llr_regular,
    )
