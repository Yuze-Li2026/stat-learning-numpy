# -*- coding: utf-8 -*-
"""第9章 EM 算法（纯 NumPy 实现）：三硬币模型与高斯混合模型。

参考：《统计学习方法》(第2版) 第9章。
"""
import numpy as np

LOG2PI = np.log(2.0 * np.pi)


class ThreeCoinEM(object):
    """三硬币模型（书例9.1）：EM 算法估计 π, p, q。

    硬币 A 正面概率 π（决定掷 B 或 C）；B 正面概率 p；C 正面概率 q。
    E 步（书式9.5/9.6）计算隐变量后验 μ_i = P(A 正面 | y_i)；
    M 步（书式9.7-9.9）极大化 Q 函数。
    """

    def __init__(self, pi0=0.5, p0=0.5, q0=0.5, n_iter=50, tol=1e-12):
        self.pi0, self.p0, self.q0 = pi0, p0, q0
        self.n_iter = n_iter
        self.tol = tol

    def fit(self, Y, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        Y = np.asarray(Y, dtype=float)
        pi, p, q = self.pi0, self.p0, self.q0
        hist = [(pi, p, q)]
        for _ in range(self.n_iter):
            # E 步：书式9.5/9.6
            p1 = pi * p ** Y * (1.0 - p) ** (1.0 - Y)
            p0 = (1.0 - pi) * q ** Y * (1.0 - q) ** (1.0 - Y)
            mu = p1 / (p1 + p0)
            # M 步：书式9.7-9.9
            pi_new = float(mu.mean())
            p_new = float(np.sum(mu * Y) / np.sum(mu))
            q_new = float(np.sum((1.0 - mu) * Y) / np.sum(1.0 - mu))
            hist.append((pi_new, p_new, q_new))
            if max(abs(pi_new - pi), abs(p_new - p), abs(q_new - q)) < self.tol:
                break
            pi, p, q = pi_new, p_new, q_new
        self.pi_, self.p_, self.q_ = pi_new, p_new, q_new
        self.history_ = np.array(hist)
        return self


class GaussianMixture(object):
    """高斯混合模型的 EM 算法（书9.2.2）。

    E 步：响应度 γ_ik（书式9.25/9.26）；M 步：更新权重、均值、协方差（书式9.27-9.29）。
    """

    def __init__(self, n_components=3, n_iter=100, tol=1e-6, reg=1e-6):
        self.n_components = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.reg = reg

    def _log_gauss(self, X):
        n, d = X.shape
        K = self.n_components
        logp = np.zeros((n, K))
        for k in range(K):
            cov = self.covs_[k]
            dX = X - self.means_[k]
            inv = np.linalg.inv(cov)
            quad = np.sum(np.dot(dX, inv) * dX, axis=1)
            sign, logdet = np.linalg.slogdet(cov)
            logp[:, k] = np.log(self.weights_[k]) \
                - 0.5 * (d * LOG2PI + logdet + quad)
        return logp

    def fit(self, X, y=None):
        rng = np.random.RandomState(42)
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        K = self.n_components
        idx = rng.choice(n, K, replace=False)          # 初始化均值：随机样本
        self.means_ = X[idx].copy()
        self.covs_ = np.array(
            [np.cov(X.T) + self.reg * np.eye(d) for _ in range(K)])
        self.weights_ = np.ones(K) / K
        self.loglik_history_ = []
        for _ in range(self.n_iter):
            logp = self._log_gauss(X)                  # log[w_k N(x|μ_k,Σ_k)]
            m = logp.max(axis=1, keepdims=True)
            p = np.exp(logp - m)
            gamma = p / p.sum(axis=1, keepdims=True)   # E 步：书式9.26
            ll = float(np.mean(m[:, 0] + np.log(p.sum(axis=1))))
            self.loglik_history_.append(ll)
            # M 步：书式9.27-9.29
            Nk = gamma.sum(axis=0)
            self.weights_ = Nk / n
            self.means_ = np.dot(gamma.T, X) / Nk[:, None]
            for k in range(K):
                dX = X - self.means_[k]
                self.covs_[k] = np.dot(gamma[:, k] * dX.T, dX) / Nk[k] \
                    + self.reg * np.eye(d)
            if len(self.loglik_history_) > 1 \
                    and abs(ll - self.loglik_history_[-2]) < self.tol:
                break
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        logp = self._log_gauss(X)
        m = logp.max(axis=1, keepdims=True)
        p = np.exp(logp - m)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        """响应度最大的簇（硬聚类）。"""
        return np.argmax(self.predict_proba(X), axis=1)
