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
            if len(vals) < 2:
                continue
            thrs = 0.5 * (vals[:-1] + vals[1:])
            for pol in (1.0, -1.0):                  # 优先 +1 极性
                for s in thrs[::-1]:                 # 阈值降序：平局取较大阈值
                    pred = pol * np.where(X[:, j] <= s, 1.0, -1.0)
                    err = float(np.sum(D[pred != y]))
                    if best is None or err < best[0]:
                        best = (err, j, s, pol)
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
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(X)
        D = np.ones(n) / n                     # 书式8.1 初值
        self.estimators_ = []
        self.alphas_ = []
        self.errs_ = []
        f = np.zeros(n)
        for _ in range(self.n_estimators):
            G = DecisionStump().fit(X, y, D)
            e = G.err_
            if e <= 1e-12 or e >= 0.5:         # 无弱分类器可提升时停止
                break
            alpha = 0.5 * np.log((1.0 - e) / e)            # 书式8.2
            D = D * np.exp(-alpha * y * G.predict(X))      # 书式8.4
            D = D / D.sum()                                # 书式8.5
            f = f + alpha * G.predict(X)
            self.estimators_.append(G)
            self.alphas_.append(alpha)
            self.errs_.append(e)
            if np.all(np.sign(f) == y):        # 训练误差为 0 时提前停止（书例8.1 三轮即停）
                break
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
        return np.sign(self.decision_function(X)).astype(int)

    def staged_predict(self, X):
        """每一轮之后组合分类器的预测（画误差曲线用）。"""
        X = np.asarray(X, dtype=float)
        f = np.zeros(len(X))
        outs = []
        for a, G in zip(self.alphas_, self.estimators_):
            f += a * G.predict(X)
            outs.append(np.sign(f).astype(int))
        return outs
