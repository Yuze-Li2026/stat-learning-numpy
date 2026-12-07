# -*- coding: utf-8 -*-
"""第17章 潜在语义分析（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第17章。
"""
from collections import Counter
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

    @staticmethod
    def _term_counts(tokenized, word_indices):
        X = np.zeros((len(tokenized), len(word_indices)))
        for i, words in enumerate(tokenized):
            for word, count in Counter(words).items():
                if word in word_indices:
                    X[i, word_indices[word]] = count
        return X

    def fit(self, docs, y=None):
        if self.weighting not in ("tf", "tfidf"):
            raise ValueError("weighting 仅支持 tf / tfidf")
        if not isinstance(self.n_topics, (int, np.integer)) or self.n_topics < 1:
            raise ValueError("n_topics 必须为正整数")
        docs = list(docs)
        tokenized = [tokenize(doc) for doc in docs]
        freq = Counter(word for words in tokenized for word in words)
        if not freq:
            raise ValueError("训练语料中没有可用词项")
        vocab = sorted(freq, key=freq.get, reverse=True)
        word_indices = {word: i for i, word in enumerate(vocab)}
        X = self._term_counts(tokenized, word_indices)
        idf = np.ones(len(vocab))
        if self.weighting == "tfidf":
            idf = np.log((len(docs) + 1.0) / ((X > 0).sum(axis=0) + 1.0)) + 1.0
            X *= idf
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        k = min(self.n_topics, len(S))
        self.docs_, self.vocab_, self.X_ = docs, vocab, X
        self._word_indices, self.idf_ = word_indices, idf
        self.U_ = U[:, :k]
        self.S_ = S[:k]
        self.Vt_ = Vt[:k]
        return self

    def transform(self, docs=None):
        """文档到潜在语义空间（docs=None 时返回训练文档表示 U_k S_k）。"""
        if docs is None:
            return self.U_ * self.S_[None, :]
        X = self._term_counts([tokenize(doc) for doc in docs], self._word_indices)
        X *= self.idf_
        return np.dot(X, self.Vt_.T)

    def _cosine(self, a, b):
        na = np.linalg.norm(a, axis=1, keepdims=True) + 1e-300
        nb = np.linalg.norm(b, axis=1, keepdims=True) + 1e-300
        return np.dot(a / na, (b / nb).T)

    def query(self, text, topn=5):
        """余弦相似度检索最近文档，返回 [(文档下标, 相似度)]。"""
        sims = self._cosine(self.transform([text]), self.transform())[0]
        idx = np.argsort(sims)[::-1][:topn]
        return [(int(i), float(sims[i])) for i in idx]
