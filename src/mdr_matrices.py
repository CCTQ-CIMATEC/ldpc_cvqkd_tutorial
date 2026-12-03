#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


class MDRRotation:
    """
    Gera as matrizes de Hurwitz-Radon e executa as operações
    da Reconciliação Multidimensional (MDR).

    Parameters
    ----------
    d : int
        Dimensão da reconciliação. Valores suportados:
        2, 4 e 8.
    """

    def __init__(self, d):
        if d not in (2, 4, 8):
            raise ValueError(
                "Dimension not supported. "
                "Use d = 2, 4 or 8."
            )

        self.d = d
        self.A_list = self._rotation_matrix_generation()

    def _rotation_matrix_generation(self):
        """
        Generate the Hurwitz-Radon matrix family
        for the selected dimension.
        """

        if self.d == 2:
            base = self._d2_matrix_generation()
            return base[[0, 2]]

        if self.d == 4:
            return self._d4_matrix_generation()

        return self._d8_matrix_generation()
    
    @staticmethod
    def _d2_matrix_generation():
        """
        Gera as quatro matrizes reais 2x2 utilizadas como
        matrizes-base dos produtos de Kronecker.
        """
        k0 = np.array(
            [
                [1, 0],
                [0, 1],
            ],
            dtype=np.float64,
        )

        k1 = np.array(
            [
                [0, 1],
                [1, 0],
            ],
            dtype=np.float64,
        )

        k2 = np.array(
            [
                [0, -1],
                [1, 0],
            ],
            dtype = np.float64,
        )

        k3 = np.array(
            [
                [1, 0],
                [0, -1],
            ],
            dtype=np.float64,
        )

        return np.array(
            [k0, k1, k2, k3],
            dtype=np.float64,
        )

    def _d4_matrix_generation(self):
        """
        Gera as quatro matrizes ortogonais 4x4.
        """
        k0, k1, k2, k3 = self._d2_matrix_generation()

        A1 = np.kron(k0, k0)
        A2 = np.kron(k3, k2)
        A3 = np.kron(k2, k0)
        A4 = np.kron(k1, k2)

        return np.array(
            [A1, A2, A3, A4],
            dtype=np.float64,
        )

    def _d8_matrix_generation(self):
        """
        Gera as oito matrizes ortogonais 8x8.
        """
        k0, k1, k2, k3 = self._d2_matrix_generation()

        A1 = np.kron(
            np.kron(k0, k0),
            k0,
        )

        A2 = np.kron(
            np.kron(k3, k3),
            k2,
        )

        A3 = np.kron(
            np.kron(k3, k2),
            k0,
        )

        A4 = np.kron(
            np.kron(k3, k1),
            k2,
        )

        A5 = np.kron(
            np.kron(k2, k0),
            k0,
        )

        A6 = np.kron(
            np.kron(k1, k0),
            k2,
        )

        A7 = np.kron(
            np.kron(k1, k2),
            k3,
        )

        A8 = np.kron(
            np.kron(k1, k2),
            k1,
        )

        return np.array(
            [
                A1,
                A2,
                A3,
                A4,
                A5,
                A6,
                A7,
                A8,
            ],
            dtype=np.float64,
        )

    def _validate_vector(self, vector, name):
        """
        Valida se o vetor possui dimensão compatível com d.
        """
        vector = np.asarray(
            vector,
            dtype=np.float64,
        ).ravel()

        if vector.size != self.d:
            raise ValueError(
                f"{name} deve possuir dimensão {self.d}. "
                f"Dimensão recebida: {vector.size}."
            )

        return vector

    def compute_alpha_i(self, A, y, u):
        """
        Calcula um coeficiente:

            alpha_i = <A_i y, u>
        """
        A = np.asarray(
            A,
            dtype=np.float64,
        )

        y = self._validate_vector(
            y,
            "y",
        )

        u = self._validate_vector(
            u,
            "u",
        )

        if A.shape != (self.d, self.d):
            raise ValueError(
                f"A deve possuir formato "
                f"({self.d}, {self.d})."
            )

        Ay = A @ y

        alpha_i = np.inner(
            Ay,
            u,
        )

        return float(alpha_i)

    def compute_alphas(self, y, u):
        """
        Calcula todos os coeficientes:

            alpha_i = <A_i y, u>
        """
        y = self._validate_vector(
            y,
            "y",
        )

        u = self._validate_vector(
            u,
            "u",
        )

        alphas = []

        for A in self.A_list:
            alpha_i = self.compute_alpha_i(
                A=A,
                y=y,
                u=u,
            )

            alphas.append(alpha_i)

        return np.asarray(
            alphas,
            dtype=np.float64,
        )

    def compute_M(self, y, u):
        """
        Constrói a matriz de mapeamento:

            M(y,u) = sum_i alpha_i A_i
        """
        alphas = self.compute_alphas(
            y=y,
            u=u,
        )

        M = np.zeros(
            (self.d, self.d),
            dtype=np.float64,
        )

        for alpha_i, A in zip(
            alphas,
            self.A_list,
        ):
            M += alpha_i * A

        return M

    def apply(self, x, y, u):
        """
        Aplica a matriz de mapeamento sobre x:

            v = M(y,u)x
        """
        x = self._validate_vector(
            x,
            "x",
        )

        M = self.compute_M(
            y=y,
            u=u,
        )

        return M @ x

    def verify_orthogonality(self, tolerance=1e-10):
        """
        Verifica se todas as matrizes satisfazem:

            A_i.T @ A_i = I
        """
        identity = np.eye(
            self.d,
            dtype=np.float64,
        )

        results = []

        for A in self.A_list:
            is_orthogonal = np.allclose(
                A.T @ A,
                identity,
                atol=tolerance,
            )

            results.append(is_orthogonal)

        return np.asarray(
            results,
            dtype=bool,
        )

    def get_matrices(self):
        """
        Retorna uma cópia das matrizes de rotação.
        """
        return self.A_list.copy()

    def __repr__(self):
        return (
            f"MDRRotation("
            f"d={self.d}, "
            f"number_of_matrices={len(self.A_list)}"
            f")"
        )


def rotation_matrix_generation(d):
    """Return the Hurwitz-Radon matrix family for dimension ``d``."""

    return list(MDRRotation(d).get_matrices())


def d2_matrix_generation():
    """Return the 2D Hurwitz-Radon base matrices."""

    return rotation_matrix_generation(2)


def d4_matrix_generation():
    """Return the 4D Hurwitz-Radon base matrices."""

    return rotation_matrix_generation(4)


def d8_matrix_generation():
    """Return the 8D Hurwitz-Radon base matrices."""

    return rotation_matrix_generation(8)


def compute_alpha_i(A, y, u):
    """Compute one MDR coefficient ``<A_i y, u>``."""

    d = np.asarray(A).shape[0]
    return MDRRotation(d).compute_alpha_i(A, y, u)


def compute_alphas(A_list, y, u):
    """Compute all MDR coefficients for a matrix family."""

    return np.asarray([compute_alpha_i(A, y, u) for A in A_list], dtype=np.float64)


def compute_M(A_list, y, u):
    """Build the MDR mapping matrix from a matrix family and vectors."""

    alphas = compute_alphas(A_list, y, u)
    M = np.zeros_like(np.asarray(A_list[0], dtype=np.float64))
    for alpha_i, A in zip(alphas, A_list):
        M += alpha_i * np.asarray(A, dtype=np.float64)
    return M
