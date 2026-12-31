# -*- coding: utf-8 -*-
"""第2章 感知机：原始形式与对偶形式（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第2章。
随机性统一使用 np.random.RandomState(42)。
"""
import numpy as np


class Perceptron(object):
    """感知机原始形式（随机梯度下降，书算法2.1）。

    f(x) = sign(w·x + b)，损失函数为误分类点到超平面的距离之和（书式2.4）。
    """

    def __init__(self, eta=1.0, max_iter=1000):
        self.eta = eta
        self.max_iter = max_iter
        self.w = None
        self.b = None
        self.errors_ = []   # 每轮迭代的误分类点数（书式2.4 的损失非负项个数）

    def fit(self, X, y, shuffle=True):
        """训练。X: (n_samples, n_features)；y ∈ {+1, -1}。

        shuffle=False 时按样本自然顺序遍历（复现书中例2.1 的经典解）。
        """
        rng = np.random.RandomState(42)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = X.shape[0]
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.errors_ = []
        for _ in range(self.max_iter):
            order = rng.permutation(n) if shuffle else np.arange(n)
            n_err = 0
            for i in order:
                if y[i] * (np.dot(self.w, X[i]) + self.b) <= 0:  # 书式2.3 误分类条件
                    self.w += self.eta * y[i] * X[i]             # 书式2.6
                    self.b += self.eta * y[i]                    # 书式2.7
                    n_err += 1
            self.errors_.append(n_err)
            if n_err == 0:
                break
        return self

    def predict(self, X):
        """预测标签 {+1, -1}。"""
        X = np.asarray(X, dtype=float)
        return np.sign(np.dot(X, self.w) + self.b).astype(int)


class DualPerceptron(object):
    """感知机对偶形式（书算法2.2）。

    以 Gram 矩阵预存内积，α_i 随误分类累积；w = Σ α_i y_i x_i（书式2.10/2.11）。
    """

    def __init__(self, eta=1.0, max_iter=1000):
        self.eta = eta
        self.max_iter = max_iter
        self.alpha = None
        self.b = 0.0
        self.w = None
        self.errors_ = []

    def fit(self, X, y, shuffle=True):
        """训练。shuffle=False 按自然顺序遍历（复现书中例2.1）。"""
        rng = np.random.RandomState(42)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = X.shape[0]
        self.X_ = X
        self.y_ = y
        self.alpha = np.zeros(n)
        self.b = 0.0
        gram = np.dot(X, X.T)                  # 书式2.13 Gram 矩阵
        self.errors_ = []
        for _ in range(self.max_iter):
            order = rng.permutation(n) if shuffle else np.arange(n)
            n_err = 0
            for i in order:
                # 书式2.12：y_i(Σ_j α_j y_j x_j·x_i + b) <= 0
                if y[i] * (np.dot(self.alpha * y, gram[i]) + self.b) <= 0:
                    self.alpha[i] += self.eta
                    self.b += self.eta * y[i]
                    n_err += 1
            self.errors_.append(n_err)
            if n_err == 0:
                break
        self.w = np.dot(self.alpha * y, X)     # 书式2.10
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.sign(np.dot(X, self.w) + self.b).astype(int)
