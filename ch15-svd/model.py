# -*- coding: utf-8 -*-
"""第15章 奇异值分解（纯 NumPy 实现）：子空间迭代 + Rayleigh-Ritz。

参考：《统计学习方法》(第2版) 第15章。
"""
import numpy as np


class SVD(object):
    """截断奇异值分解（书15.1/15.4 的计算思想）。

    对 A^T A 做子空间迭代（幂法推广）求前 k 大特征对，再经 Rayleigh-Ritz
    在子空间内精确对角化；S = sqrt(λ)，V 为右奇异向量，U = A V S^{-1}。
    """

    def __init__(self, n_iter=200, tol=0.0):
        self.n_iter = n_iter
        self.tol = tol

    def fit(self, X, k=None, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        A = np.asarray(X, dtype=float)
        m, n = A.shape
        k = min(m, n) if k is None else int(k)
        M = np.dot(A.T, A)                     # 对称半正定矩阵
        Q = rng.randn(n, k)
        for _ in range(self.n_iter):           # 子空间迭代（幂法推广）
            Z = np.dot(M, Q)
            Q, _ = np.linalg.qr(Z)
        H = np.dot(Q.T, np.dot(M, Q))          # Rayleigh-Ritz 子空间对角化
        vals, Vr = np.linalg.eigh(H)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        Vr = Vr[:, order]
        vals = np.maximum(vals, 0.0)
        S = np.sqrt(vals)
        V = np.dot(Q, Vr)                      # n×k 右奇异向量
        U = np.zeros((m, k))
        ok = S > 1e-10
        U[:, ok] = np.dot(A, V[:, ok]) / S[None, ok]   # U = A V S^{-1}
        self.U_ = U
        self.S_ = S
        self.V_ = V
        self.Vt_ = V.T
        return self

    def reconstruct(self, k=None):
        """低秩重构 A_k = U_k S_k V_k^T（书式15.8 截断 SVD）。"""
        k = len(self.S_) if k is None else int(k)
        return np.dot(self.U_[:, :k] * self.S_[None, :k], self.Vt_[:k])
