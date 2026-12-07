# -*- coding: utf-8 -*-
"""第4章 朴素贝叶斯法（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第4章 4.1-4.2（朴素贝叶斯部分）。
"""
import numpy as np


class NaiveBayes(object):
    """朴素贝叶斯分类器（书4.1-4.2）。

    基于条件独立假设（书式4.2），用后验概率最大化分类（书式4.1/4.3/4.4）。

    likelihood 支持：
    - 'gaussian'：连续特征，每类每特征估计均值/方差的正态似然；
    - 'multinomial'：离散特征，频率估计 P(X^(j)=v | Y=ck)，alpha 为拉普拉斯平滑
      （alpha=0 为极大似然估计(书式4.8)；alpha>0 为贝叶斯估计(书式4.10)）。
    """

    def __init__(self, likelihood="gaussian", alpha=0.0, var_eps=1e-9):
        self.likelihood = likelihood
        self.alpha = alpha
        self.var_eps = var_eps

    def fit(self, X, y):
        if self.likelihood not in ("gaussian", "multinomial"):
            raise ValueError("likelihood 仅支持 gaussian / multinomial")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha 必须为有限非负数")
        if not np.isfinite(self.var_eps) or self.var_eps <= 0:
            raise ValueError("var_eps 必须为有限正数")
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])  # 书式4.8
        if self.likelihood == "gaussian":
            X = X.astype(float)
            self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
            self.vars_ = np.array([X[y == c].var(axis=0) for c in self.classes_])
        else:
            self.values_ = [np.unique(X[:, j]) for j in range(X.shape[1])]
            # P(X^(j)=v | Y=ck) = (N_kjv + alpha) / (N_k + alpha * S_j)（书式4.10，S_j 为取值数）
            self.cond_ = {}
            for ci, c in enumerate(self.classes_):
                Xc = X[y == c]
                for j in range(X.shape[1]):
                    for v in self.values_[j]:
                        nv = float(np.sum(Xc[:, j] == v))
                        self.cond_[(ci, j, v)] = (nv + self.alpha) / (
                            len(Xc) + self.alpha * len(self.values_[j]))
        return self

    def _log_proba(self, X):
        """未归一化的对数联合概率 log[P(Y=ck) * Π_j P(X^(j)|Y=ck)]。"""
        X = np.asarray(X)
        n = X.shape[0]
        logp = np.empty((n, len(self.classes_)))
        for ci in range(len(self.classes_)):
            lp = np.log(self.priors_[ci]) + np.zeros(n)
            if self.likelihood == "gaussian":
                Xf = X.astype(float)
                for j in range(X.shape[1]):
                    v = self.vars_[ci, j] + self.var_eps
                    lp += -0.5 * np.log(2.0 * np.pi * v) \
                        - (Xf[:, j] - self.means_[ci, j]) ** 2 / (2.0 * v)
            else:
                for j in range(X.shape[1]):
                    with np.errstate(divide="ignore"):
                        lp += np.log([self.cond_.get((ci, j, xv), 1e-300)
                                      for xv in X[:, j]])
            logp[:, ci] = lp
        # 无平滑时，未见过的取值组合可能令所有类别的联合概率为零。
        logp[np.isneginf(logp).all(axis=1)] = np.log(self.priors_)
        return logp

    def predict_proba(self, X):
        """后验概率 P(Y=ck|X)（书式4.3/4.4，log-softmax 归一化）。"""
        logp = self._log_proba(X)
        z = logp.max(axis=1, keepdims=True)
        p = np.exp(logp - z)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        """后验概率最大化的类别（书式4.1）。"""
        return self.classes_[np.argmax(self._log_proba(X), axis=1)]
