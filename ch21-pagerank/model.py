# -*- coding: utf-8 -*-
"""第21章 PageRank 算法（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第21章。
"""
import numpy as np


class PageRank(object):
    """PageRank（书21章）：幂迭代求平稳分布（书算法21.1）。

    随机游走模型（书21.1）：以概率 d 沿出边转移、以概率 1-d 均匀随机跳转，
    PageRank 为平稳分布，迭代式：
        R = d M^T R + (1-d)/n · 1
    其中 M 为随机转移矩阵（M[i,j] = 1/出度(i) 当 i→j，书21.3）。
    """

    def __init__(self, damping=0.85, tol=1e-12, max_iter=200):
        self.damping = damping
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, adjacency, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        A = np.asarray(adjacency, dtype=float)
        n = A.shape[0]
        outdeg = A.sum(axis=1)
        M = np.zeros_like(A)
        for i in range(n):
            if outdeg[i] > 0:
                M[i] = A[i] / outdeg[i]        # 随机转移矩阵（书21.3）
        x = np.ones(n) / n                     # 初始分布均匀（书21.2 假设）
        self.residual_history_ = []
        for _ in range(self.max_iter):
            x_new = self.damping * np.dot(M.T, x) \
                + (1.0 - self.damping) / n
            delta = float(np.linalg.norm(x_new - x, 1))
            self.residual_history_.append(delta)
            x = x_new
            if delta < self.tol:
                break
        self.ranks_ = x
        self.M_ = M
        return self

    def predict(self, X=None):
        """返回 PageRank 值向量。"""
        return self.ranks_
