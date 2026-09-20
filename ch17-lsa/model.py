# -*- coding: utf-8 -*-
"""第17章 潜在语义分析（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第17章。
"""
import re

import numpy as np

STOPWORDS = set(("the a an and or of to in for on with is are was were be been "
                 "it its this that these those as at by from i you he she we "
                 "they but not have has had do does did").split())


def tokenize(text):
    """简易英文分词：小写 + 正则取词 + 去停用词与短词。"""
    return [w for w in re.findall(r"[a-z]+", text.lower())
            if len(w) > 2 and w not in STOPWORDS]


class LSA(object):
    """潜在语义分析（书17章）：词频(-逆文档频率)矩阵 + 截断 SVD + 余弦相似度检索。

    说明：本章重点是 LSA 本身而非 SVD 算法（SVD 的自实现见 ch15-svd），
    故此处直接调用 np.linalg.svd 做截断 SVD。
    """

    def __init__(self, n_topics=3, weighting="tfidf"):
        self.n_topics = n_topics
        self.weighting = weighting

    def _build_matrix(self, docs):
        if not hasattr(self, "vocab_"):           # 首次构建词典
            freq = {}
            for d in docs:
                for w in tokenize(d):
                    freq[w] = freq.get(w, 0) + 1
            self.vocab_ = [w for w, _ in
                           sorted(freq.items(), key=lambda kv: -kv[1])]
        wid = {w: i for i, w in enumerate(self.vocab_)}
        X = np.zeros((len(docs), len(self.vocab_)))
        for i, d in enumerate(docs):
            for w in tokenize(d):
                if w in wid:
                    X[i, wid[w]] += 1
        if self.weighting == "tfidf":
            df = (X > 0).sum(axis=0)
            idf = np.log((len(docs) + 1.0) / (df + 1.0)) + 1.0
            X = X * idf[None, :]
        return X

    def fit(self, docs, y=None):
        rng = np.random.RandomState(42)          # 接口约定：固定随机种子
        self.docs_ = list(docs)
        self.X_ = self._build_matrix(self.docs_)
        U, S, Vt = np.linalg.svd(self.X_, full_matrices=False)
        k = min(self.n_topics, len(S))
        self.U_ = U[:, :k]
        self.S_ = S[:k]
        self.Vt_ = Vt[:k]
        return self

    def transform(self, docs=None):
        """文档到潜在语义空间（docs=None 时返回训练文档表示 U_k S_k）。"""
        if docs is None:
            return self.U_ * self.S_[None, :]
        X = self._build_matrix(list(docs))
        return np.dot(X, self.Vt_.T)

    def _cosine(self, a, b):
        na = np.linalg.norm(a, axis=1, keepdims=True) + 1e-300
        nb = np.linalg.norm(b, axis=1, keepdims=True) + 1e-300
        return np.dot(a / na, (b / nb).T)

    def query(self, text, topn=5):
        """余弦相似度检索最近文档，返回 [(文档下标, 相似度)]。"""
        q = self._build_matrix([text])
        qv = np.dot(q, self.Vt_.T)
        sims = self._cosine(qv, self.U_ * self.S_[None, :])[0]
        idx = np.argsort(sims)[::-1][:topn]
        return [(int(i), float(sims[i])) for i in idx]
