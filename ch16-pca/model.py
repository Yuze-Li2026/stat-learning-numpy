# -*- coding: utf-8 -*-
"""第16章 主成分分析（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第16章。
"""
import numpy as np


class PCA(object):
    """主成分分析（书16.2 样本主成分）：样本协方差矩阵特征分解。

    y = A^T x 将样本投影到前 k 个主方向（方差最大方向）；
    协方差矩阵 S = X_c^T X_c / (n-1)（书式16.25）。
    """

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        S = np.dot(Xc.T, Xc) / (n - 1.0)       # 样本协方差矩阵（书式16.25）
        vals, vecs = np.linalg.eigh(S)         # 升序特征对
        order = np.argsort(vals)[::-1]
        self.explained_variance_ = vals[order]
        self.explained_variance_ratio_ = \
            self.explained_variance_ / np.sum(vals)
        k = min(self.n_components, d)
        self.components_ = vecs[:, order][:, :k].T   # (k, d) 主方向
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.dot(X - self.mean_, self.components_.T)

    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=float)
        return np.dot(Z, self.components_) + self.mean_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
