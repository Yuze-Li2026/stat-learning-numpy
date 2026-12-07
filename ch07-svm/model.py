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

    def __init__(self, C=1.0, kernel="linear", gamma=1.0, tol=1e-3,
                 max_passes=10, max_iter=1000):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        self.max_iter = max_iter

    def _kernel(self, a, b=None):
        if b is None:
            b = a
        if self.kernel == "linear":
            return np.dot(a, b.T)
        if self.kernel == "rbf":
            aa = np.sum(a * a, axis=1)[:, None]
            bb = np.sum(b * b, axis=1)[None, :]
            d2 = np.maximum(aa + bb - 2.0 * np.dot(a, b.T), 0.0)
            return np.exp(-self.gamma * d2)    # 书式7.56
        raise ValueError("kernel 仅支持 linear / rbf")

    def _step(self, i, j, K, y, a, E, b):
        ai, aj = a[i], a[j]
        # 剪辑边界 L, H（书式7.100-7.103）
        if y[i] != y[j]:
            lo = max(0.0, aj - ai)
            hi = min(self.C, self.C + aj - ai)
        else:
            lo = max(0.0, ai + aj - self.C)
            hi = min(self.C, ai + aj)
        if lo >= hi:
            return None

        eta = K[i, i] + K[j, j] - 2.0 * K[i, j]   # 书式7.107
        slope = y[j] * (E[i] - E[j])
        if eta <= 0.0:
            # 两个样本相同时，该方向的对偶目标退化为线性函数。
            aj_new = hi if slope > 0 else lo if slope < 0 else aj
        elif slope >= eta * (hi - aj):
            aj_new = hi
        elif slope <= eta * (lo - aj):
            aj_new = lo
        else:
            aj_new = aj + slope / eta            # 书式7.106
        if abs(aj_new - aj) <= 1e-12 * min(1.0, self.C):
            return None

        ai_new = min(self.C, max(0.0, ai + y[i] * y[j] * (aj - aj_new)))
        change_i, change_j = y[i] * (ai_new - ai), y[j] * (aj_new - aj)
        score_change = change_i * K[i] + change_j * K[j]
        b1 = b - E[i] - score_change[i]
        b2 = b - E[j] - score_change[j]
        if 0.0 < ai_new < self.C:
            b_new = b1
        elif 0.0 < aj_new < self.C:
            b_new = b2
        else:
            b_new = 0.5 * (b1 + b2)
        a[i], a[j] = ai_new, aj_new
        E += score_change + (b_new - b)
        return b_new

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
            raise ValueError("X 必须是非空且有限的二维数组")
        if y.shape != (len(X),) or not np.array_equal(np.unique(y), [-1, 1]):
            raise ValueError("y 必须为每个样本提供标签，并同时包含 -1 和 +1")
        if not np.isfinite(self.C) or self.C <= 0 or not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("C 和 tol 必须为有限正数")
        if self.kernel == "rbf" and (not np.isfinite(self.gamma) or self.gamma <= 0):
            raise ValueError("RBF 核的 gamma 必须为有限正数")
        for limit in (self.max_iter, self.max_passes):
            if not isinstance(limit, (int, np.integer)) or limit < 1:
                raise ValueError("max_iter 和 max_passes 必须为正整数")
        n = X.shape[0]
        K = self._kernel(X)
        a = np.zeros(n)
        b = 0.0
        passes = 0
        for _ in range(self.max_iter):
            changed = 0
            E = np.dot(K, a * y) + b - y
            for i in range(n):
                # KKT 条件检验（书7.4.2，式7.111-7.113）
                error = y[i] * E[i]
                if not ((error < -self.tol and a[i] < self.C)
                        or (error > self.tol and a[i] > 0.0)):
                    continue
                # 误差差值最大的配对可能无法更新，依次尝试其他配对。
                for j in np.argsort(-np.abs(E[i] - E), kind="mergesort"):
                    if j != i:
                        b_new = self._step(i, j, K, y, a, E, b)
                        if b_new is not None:
                            b = b_new
                            changed += 1
                            break
            passes = passes + 1 if changed == 0 else 0
            if passes == self.max_passes:
                break
        self.alpha_ = a
        self.b_ = b
        self.X_ = X
        self.y_ = y
        sv = a > 1e-12 * min(1.0, self.C)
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
        K = self._kernel(X, self.support_vectors_)
        return np.dot(K, self.support_alphas_ * self.support_labels_) + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)
