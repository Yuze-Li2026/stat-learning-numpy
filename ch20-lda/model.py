# -*- coding: utf-8 -*-
"""第20章 潜在狄利克雷分配（纯 NumPy 实现）：collapsed Gibbs 采样。

参考：《统计学习方法》(第2版) 第20章。
"""
import numpy as np


class LDA(object):
    """LDA（书20章）：collapsed Gibbs 采样学习（书20.3 吉布斯抽样算法）。

    生成模型（书20.1）：θ_d ~ Dir(α)，φ_k ~ Dir(β)，z_dn ~ Mult(θ_d)，
    w_dn ~ Mult(φ_{z_dn})。积分掉 θ、φ 后对每个词的主题做 Gibbs 采样：
        P(z_dn=k|…) ∝ (n_{k,w_dn}+β)/(n_k+Vβ) · (n_{d,k}+α)
    """

    def __init__(self, n_topics=3, alpha=0.5, beta=0.1, n_iter=200):
        self.n_topics = n_topics
        self.alpha = alpha
        self.beta = beta
        self.n_iter = n_iter

    def fit(self, corpus, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        docs = [np.asarray(d, dtype=int) for d in corpus]
        V = int(max(max(d) for d in docs)) + 1
        K = self.n_topics
        D = len(docs)
        zs = [rng.randint(0, K, len(d)) for d in docs]
        n_zv = np.zeros((K, V))
        n_dz = np.zeros((D, K))
        n_z = np.zeros(K)
        for i, (d, z) in enumerate(zip(docs, zs)):
            for w, t in zip(d, z):
                n_zv[t, w] += 1
                n_dz[i, t] += 1
                n_z[t] += 1
        alpha, beta = self.alpha, self.beta
        self.perplexity_history_ = []
        for _ in range(self.n_iter):
            for i, (d, z) in enumerate(zip(docs, zs)):
                for j, w in enumerate(d):
                    t = z[j]
                    n_zv[t, w] -= 1
                    n_dz[i, t] -= 1
                    n_z[t] -= 1
                    p = (n_zv[:, w] + beta) / (n_z + V * beta) \
                        * (n_dz[i] + alpha)              # 书式20.24 思想
                    p /= p.sum()
                    t_new = int(rng.choice(K, p=p))
                    z[j] = t_new
                    n_zv[t_new, w] += 1
                    n_dz[i, t_new] += 1
                    n_z[t_new] += 1
            self.perplexity_history_.append(
                self._perplexity(docs, n_zv, n_dz, n_z))
        # θ、φ 的贝叶斯估计（书式20.25/20.26）
        self.topic_word_ = (n_zv + beta) / (n_z[:, None] + V * beta)
        self.doc_topic_ = (n_dz + alpha) / (n_dz.sum(axis=1, keepdims=True)
                                            + K * alpha)
        self._z = zs
        return self

    def _perplexity(self, docs, n_zv, n_dz, n_z):
        K, V = n_zv.shape
        phi = (n_zv + self.beta) / (n_z[:, None] + V * self.beta)
        theta = (n_dz + self.alpha) / (n_dz.sum(axis=1, keepdims=True)
                                       + K * self.alpha)
        logp = 0.0
        nw = 0
        for i, d in enumerate(docs):
            for w in d:
                logp += float(np.log(np.dot(theta[i], phi[:, w]) + 1e-300))
                nw += 1
        return float(np.exp(-logp / max(nw, 1)))

    def transform(self, X=None):
        """返回文档-主题分布 θ。"""
        return self.doc_topic_
