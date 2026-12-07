# -*- coding: utf-8 -*-
"""第4章 朴素贝叶斯法的贝叶斯估计（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第4章 4.2.2（贝叶斯估计 / 拉普拉斯平滑）。
"""
import numpy as np


class BayesNaiveBayes(object):
    """带拉普拉斯平滑的朴素贝叶斯（贝叶斯估计，书4.2.2）。

    为避免极大似然估计出现概率 0 的问题，在频数上统一加平滑项 lam：

    P(X^(j)=v | Y=ck) = (N_kjv + lam) / (N_k + S_j * lam)   （书式4.10，S_j 为特征取值数）
    P(Y=ck)           = (N_k + lam) / (N + K * lam)         （书式4.11，K 为类别数）

    lam=0 退化为极大似然估计；lam=1 为拉普拉斯平滑（书例4.2）。
    """

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, X, y):
        if not np.isfinite(self.lam) or self.lam < 0:
            raise ValueError("lam 必须为有限非负数")
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        n = len(y)
        # 书式4.11：P(Y=ck)
        self.priors_ = np.array([(np.sum(y == c) + self.lam) / (n + K * self.lam)
                                 for c in self.classes_])
        self.values_ = [np.unique(X[:, j]) for j in range(X.shape[1])]
        # 书式4.10：P(X^(j)=v | Y=ck)
        self.cond_ = {}
        for ci, c in enumerate(self.classes_):
            Xc = X[y == c]
            for j in range(X.shape[1]):
                for v in self.values_[j]:
                    nv = float(np.sum(Xc[:, j] == v))
                    self.cond_[(ci, j, v)] = (nv + self.lam) / (
                        len(Xc) + self.lam * len(self.values_[j]))
        return self

    def _log_proba(self, X):
        X = np.asarray(X)
        n = X.shape[0]
        logp = np.empty((n, len(self.classes_)))
        for ci in range(len(self.classes_)):
            lp = np.log(self.priors_[ci]) + np.zeros(n)
            for j in range(X.shape[1]):
                with np.errstate(divide="ignore"):
                    lp += np.log([self.cond_.get((ci, j, xv), 1e-300)
                                  for xv in X[:, j]])
            logp[:, ci] = lp
        # 无平滑时，未见过的取值组合可能令所有类别的联合概率为零。
        logp[np.isneginf(logp).all(axis=1)] = np.log(self.priors_)
        return logp

    def predict_proba(self, X):
        logp = self._log_proba(X)
        z = logp.max(axis=1, keepdims=True)
        p = np.exp(logp - z)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._log_proba(X), axis=1)]
