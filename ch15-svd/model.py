# -*- coding: utf-8 -*-
"""Truncated SVD by orthogonal subspace iteration and a projected SVD."""
import numpy as np


class SVD(object):
    """Educational range-finding method, using NumPy QR and projected SVD.

    Alternate multiplication by A and A.T with QR, avoiding an explicit
    Gram matrix. Compute the SVD of A @ Q in the reduced search space.
    Singular vectors in zero singular-value subspaces need not be unique.
    """

    def __init__(self, n_iter=200, tol=1e-10):
        if not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
            raise ValueError("n_iter must be a positive integer")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        self.n_iter = n_iter
        self.tol = tol

    def fit(self, X, k=None, y=None):
        A = np.asarray(X, dtype=float)
        if A.ndim != 2 or min(A.shape) == 0 or not np.all(np.isfinite(A)):
            raise ValueError("X must be a nonempty finite matrix")
        m, n = A.shape
        limit = min(m, n)
        k = limit if k is None else k
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= limit:
            raise ValueError("k must be an integer between 1 and min(X.shape)")
        scale = float(np.max(np.abs(A)))
        scaled = A / scale if scale > 0 else A.copy()
        scale = scale if scale > 0 else 1.0
        width = min(limit, k + 8)
        rng = np.random.RandomState(42)
        if width == n:
            Q = np.eye(n)
        elif width == m:
            Q, _ = np.linalg.qr(scaled.T, mode="reduced")
        else:
            Q, _ = np.linalg.qr(rng.randn(n, width), mode="reduced")
            for _ in range(self.n_iter):
                left, _ = np.linalg.qr(scaled @ Q, mode="reduced")
                next_Q, _ = np.linalg.qr(scaled.T @ left, mode="reduced")
                distance = np.linalg.norm(next_Q - Q @ (Q.T @ next_Q))
                Q = next_Q
                if self.tol > 0 and distance <= self.tol:
                    break
        # Projected SVD keeps U and V orthonormal even for zero values.
        U, singulars, Wt = np.linalg.svd(scaled @ Q, full_matrices=False)
        V = Q @ Wt.T
        self.U_ = U[:, :k]
        with np.errstate(over="raise", invalid="raise"):
            self.S_ = singulars[:k] * scale
        self.V_ = V[:, :k]
        self.Vt_ = self.V_.T
        return self

    def reconstruct(self, k=None):
        k = len(self.S_) if k is None else k
        if not isinstance(k, (int, np.integer)) or not 0 <= k <= len(self.S_):
            raise ValueError("invalid truncation rank")
        return (self.U_[:, :k] * self.S_[None, :k]) @ self.Vt_[:k]
