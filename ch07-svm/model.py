# -*- coding: utf-8 -*-
"""第7章 支持向量机（纯 NumPy 实现）：SMO 求解对偶问题。

参考：《统计学习方法》(第2版) 第7章。
"""
import numpy as np


class SVM(object):
    """支持向量机：软间隔 + 核技巧，SMO 求解对偶问题（书7.4）。

    对偶问题（书式7.95）：
        min 1/2 ΣΣ α_i α_j y_i y_j K(x_i,x_j) - Σ α_i
        s.t. Σ α_i y_i = 0, 0 ≤ α_i ≤ C
    采用书7.4.2 的两变量优化（式7.98-7.110）与误差缓存启发式选点。
    """

    def __init__(self, C=1.0, kernel="linear", gamma=1.0, tol=1e-3, max_passes=10):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes

    def _kernel(self, a, b=None):
        if b is None:
            b = a
        if self.kernel == "linear":
            return np.dot(a, b.T)
        if self.kernel == "rbf":
            aa = np.sum(a * a, axis=1)[:, None]
            bb = np.sum(b * b, axis=1)[None, :]
            return np.exp(-self.gamma * (aa + bb - 2.0 * np.dot(a, b.T)))  # 书式7.56
        raise ValueError("kernel 仅支持 linear / rbf")

    def fit(self, X, y):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = X.shape[0]
        K = self._kernel(X)
        a = np.zeros(n)
        b = 0.0
        passes = 0
        while passes < self.max_passes:
            changed = 0
            f = np.dot(K, a * y) + b
            E = f - y
            for i in range(n):
                Ei = E[i]
                # KKT 条件检验（书7.4.2，式7.111-7.113）
                if (y[i] * Ei < -self.tol and a[i] < self.C) \
                        or (y[i] * Ei > self.tol and a[i] > 0):
                    j = int(np.argmax(np.abs(Ei - E)))
                    if j == i:
                        j = (i + 1) % n
                    Ej = E[j]
                    ai, aj = a[i], a[j]
                    # 剪辑边界 L, H（书式7.100-7.103）
                    if y[i] != y[j]:
                        L = max(0.0, aj - ai)
                        H = min(self.C, self.C + aj - ai)
                    else:
                        L = max(0.0, ai + aj - self.C)
                        H = min(self.C, ai + aj)
                    if L == H:
                        continue
                    eta = K[i, i] + K[j, j] - 2.0 * K[i, j]     # 书式7.107
                    if eta <= 0:
                        continue
                    ajn = aj + y[j] * (Ei - Ej) / eta           # 书式7.106
                    if ajn > H:
                        ajn = H                                  # 书式7.108
                    elif ajn < L:
                        ajn = L
                    if abs(ajn - aj) < 1e-6:
                        continue
                    ain = ai + y[i] * y[j] * (aj - ajn)         # 书式7.109
                    b1 = b - Ei - y[i] * (ain - ai) * K[i, i] \
                        - y[j] * (ajn - aj) * K[i, j]           # 书式7.115
                    b2 = b - Ej - y[i] * (ain - ai) * K[i, j] \
                        - y[j] * (ajn - aj) * K[j, j]           # 书式7.116
                    if 0 < ain < self.C:
                        b = b1
                    elif 0 < ajn < self.C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)
                    a[i], a[j] = ain, ajn
                    f = np.dot(K, a * y) + b
                    E = f - y
                    changed += 1
            passes = passes + 1 if changed == 0 else 0
        self.alpha_ = a
        self.b_ = b
        self.X_ = X
        self.y_ = y
        sv = a > 1e-6
        self.support_vectors_ = X[sv]
        self.support_labels_ = y[sv]
        self.support_alphas_ = a[sv]
        if self.kernel == "linear":
            self.w_ = np.dot(a * y, X)           # 书式7.25：w = Σ α_i y_i x_i
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        if self.kernel == "linear":
            return np.dot(X, self.w_) + self.b_
        K = self._kernel(X, self.X_)
        return np.dot(K, self.alpha_ * self.y_) + self.b_

    def predict(self, X):
        return np.sign(self.decision_function(X)).astype(int)
