# -*- coding: utf-8 -*-
"""第18章 概率潜在语义分析（纯 NumPy 实现）：EM 算法。

参考：《统计学习方法》(第2版) 第18章。
"""
import numpy as np


class PLSA(object):
    """概率潜在语义分析（书18章）：生成模型 P(d,w) = P(d) Σ_z P(w|z) P(z|d)。

    在文档-词频矩阵上以 EM 算法极大化对数似然：
    - E 步：P(z|d,w) ∝ P(z|d) P(w|z)（书式18.24 思想）；
    - M 步：更新 P(w|z) 与 P(z|d)（书式18.25/18.26 思想，用计数加权）。
    """

    def __init__(self, n_topics=4, n_iter=300, tol=1e-8):
        self.n_topics = n_topics
        self.n_iter = n_iter
        self.tol = tol

    def fit(self, X, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        X = np.asarray(X, dtype=float)
        n_d, n_w = X.shape
        K = self.n_topics
        pz = rng.rand(K, n_w)                  # P(w|z)
        pz /= pz.sum(axis=1, keepdims=True)
        pd = rng.rand(n_d, K)                  # P(z|d)
        pd /= pd.sum(axis=1, keepdims=True)
        self.loglik_history_ = []
        for _ in range(self.n_iter):
            # E 步：P(z|d,w)
            joint = pd[:, None, :] * pz.T[None, :, :]      # (d, w, z)
            denom = joint.sum(axis=2, keepdims=True) + 1e-300
            p = joint / denom
            # M 步
            Xp = X[:, :, None] * p                          # (d, w, z) 加权计数
            pz_new = Xp.sum(axis=0).T                       # (K, W)：Σ_d n(d,w)P(z|d,w)
            pz_new /= (pz_new.sum(axis=1, keepdims=True) + 1e-300)
            pd_new = Xp.sum(axis=1)                         # (D, K)：Σ_w n(d,w)P(z|d,w)
            pd_new /= (pd_new.sum(axis=1, keepdims=True) + 1e-300)
            # 对数似然 L = Σ_d Σ_w n(d,w) log Σ_z P(z|d)P(w|z)
            ll = float(np.sum(X * np.log(denom[:, :, 0])))
            self.loglik_history_.append(ll)
            if len(self.loglik_history_) > 1 \
                    and abs(ll - self.loglik_history_[-2]) < self.tol:
                pz, pd = pz_new, pd_new
                break
            pz, pd = pz_new, pd_new
        self.topic_word_ = pz                     # P(w|z)：(K, W)
        self.doc_topic_ = pd                      # P(z|d)：(D, K)
        return self

    def transform(self, X=None):
        """返回文档-主题分布 P(z|d)。"""
        return self.doc_topic_
