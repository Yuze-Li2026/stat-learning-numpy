# -*- coding: utf-8 -*-
"""第8章 提升方法：AdaBoost（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第8章。
"""
import numpy as np


class DecisionStump(object):
    """决策树桩弱分类器：单特征阈值切分（书8.1 例8.1）。

    在加权分布 D 下搜索误差率最小的 (特征, 阈值, 极性)：
    G(x) = pol · sign(x_j ≤ s)，pol ∈ {+1, -1}。
    平局时优先 +1 极性、较大阈值（复现书例8.1 的选取）。
    """

    def fit(self, X, y, D):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        best = None
        for j in range(X.shape[1]):
            vals = np.unique(X[:, j])
            thrs = 0.5 * vals[:-1] + 0.5 * vals[1:]
            for pol in (1.0, -1.0):                  # 优先 +1 极性
                for s in thrs[::-1]:                 # 阈值降序：平局取较大阈值
                    pred = pol * np.where(X[:, j] <= s, 1.0, -1.0)
                    err = float(np.sum(D[pred != y]))
                    if best is None or err < best[0]:
                        best = (err, j, s, pol)
        # 最后比较常量树桩，保留已有的非平凡切分平局规则。
        for pol in (1.0, -1.0):
            err = float(np.sum(D[y != pol]))
            if best is None or err < best[0]:
                best = (err, 0, np.inf, pol)
        self.err_ = best[0]
        self.feat_ = best[1]
        self.thr_ = best[2]
        self.pol_ = best[3]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.pol_ * np.where(X[:, self.feat_] <= self.thr_, 1.0, -1.0)


class AdaBoost(object):
    """AdaBoost（书算法8.1）：前向分步加法模型，指数损失最小化。

    每轮：加权误差率 e_m（书式8.1）→ 系数 α_m（书式8.2）→
    更新权值分布 D（书式8.3/8.4/8.5）；最终分类器为线性组合的符号（书式8.7）。
    """

    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
            raise ValueError("X 必须是非空且有限的二维数组")
        if y.shape != (len(X),) or not np.isin(y, [-1, 1]).all():
            raise ValueError("y 必须为每个样本提供 -1 或 +1 标签")
        n = len(X)
        D = np.ones(n) / n                     # 书式8.1 初值
        self.estimators_ = []
        self.alphas_ = []
        self.errs_ = []
        self.default_label_ = 1 if y.sum() >= 0 else -1
        f = np.zeros(n)
        for _ in range(self.n_estimators):
            G = DecisionStump().fit(X, y, D)
            e = G.err_
            if e >= 0.5:                      # 无弱分类器可提升时停止
                break
            pred = G.predict(X)
            if e == 0.0:
                alpha = sum(self.alphas_) + 1.0  # 完美树桩在组合中占主导
            else:
                alpha = 0.5 * (np.log1p(-e) - np.log(e))  # 书式8.2
            self.estimators_.append(G)
            self.alphas_.append(alpha)
            self.errs_.append(e)
            f += alpha * pred
            if e == 0.0 or np.all(np.sign(f) == y):
                break
            D *= np.exp(-alpha * y * pred)     # 书式8.4
            D /= D.sum()                       # 书式8.5
        self.alphas_ = np.array(self.alphas_)
        self.errs_ = np.array(self.errs_)
        return self

    def decision_function(self, X):
        """组合分类器 f(x) = Σ α_m G_m(x)（书式8.7 内部）。"""
        X = np.asarray(X, dtype=float)
        f = np.zeros(len(X))
        for a, G in zip(self.alphas_, self.estimators_):
            f += a * G.predict(X)
        return f

    def predict(self, X):
        return self._labels(self.decision_function(X))

    def _labels(self, scores):
        return np.where(scores == 0, self.default_label_, np.sign(scores)).astype(int)

    def staged_predict(self, X):
        """每一轮之后组合分类器的预测（画误差曲线用）。"""
        X = np.asarray(X, dtype=float)
        f = np.zeros(len(X))
        outs = []
        for a, G in zip(self.alphas_, self.estimators_):
            f += a * G.predict(X)
            outs.append(self._labels(f))
        return outs
