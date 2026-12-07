# -*- coding: utf-8 -*-
"""第3章 k 近邻法：kNN 与 kd 树（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第3章。
"""
import heapq

import numpy as np


def _minkowski(X, x, p=2):
    """闵可夫斯基距离（书式3.1），p=2 为欧氏距离。"""
    diff = np.abs(X - x)
    if p == np.inf:
        return diff.max(axis=1)
    return np.sum(diff ** p, axis=1) ** (1.0 / p)


class KNN(object):
    """k 近邻分类器：多数表决决策规则（书3.2.2）。

    参数：k 近邻数；p 距离阶数。
    """

    def __init__(self, k=3, p=2):
        self.k = k
        self.p = p

    def fit(self, X, y):
        """惰性学习：仅保存训练样本。"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or min(X.shape) == 0 or y.shape != (len(X),):
            raise ValueError("X 必须是非空的二维数组，y 必须为每个样本提供一个标签")
        if not isinstance(self.k, (int, np.integer)) or self.k < 1:
            raise ValueError("k 必须为正整数")
        if not self.p >= 1:
            raise ValueError("p 必须不小于 1")
        self.X_, self.y_ = X, y
        return self

    def predict(self, X):
        """对每个查询点找 k 近邻并多数表决。"""
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X), dtype=self.y_.dtype)
        for i in range(len(X)):
            d = _minkowski(self.X_, X[i], self.p)
            idx = np.argsort(d, kind="mergesort")[:self.k]
            vals, counts = np.unique(self.y_[idx], return_counts=True)
            out[i] = vals[np.argmax(counts)]
        return out


class _Node(object):
    """kd 树结点（用普通对象，兼容 Python 3.6）。"""
    __slots__ = ("idx", "axis", "left", "right")


class KDTree(object):
    """kd 树：构造（书算法3.3）与最近邻搜索（书算法3.4）。"""

    def __init__(self):
        self.root = None
        self.X = None
        self.y = None

    def fit(self, X, y=None):
        """构造 kd 树。X: (n, d)。"""
        X = np.asarray(X, dtype=float)
        y = None if y is None else np.asarray(y)
        if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
            raise ValueError("X 必须是非空且有限的二维数组")
        if y is not None and y.shape != (len(X),):
            raise ValueError("y 必须为每个样本提供一个标签")
        self.X, self.y = X, y
        self.root = self._build(np.arange(len(self.X)))
        return self

    def _build(self, idxs):
        if len(idxs) == 0:
            return None
        # 书3.3.1：选择方差最大的坐标轴作为切分维度
        axis = int(np.argmax(np.var(self.X[idxs], axis=0)))
        order = np.argsort(self.X[idxs, axis])
        idxs = idxs[order]
        mid = len(idxs) // 2
        node = _Node()
        node.idx = int(idxs[mid])
        node.axis = axis
        node.left = self._build(idxs[:mid])
        node.right = self._build(idxs[mid + 1:])
        return node

    def query(self, x, k=1):
        """最近邻搜索（书算法3.4，带回溯检查）。返回 [(dist, 训练样本下标)]。"""
        if self.root is None:
            raise ValueError("请先调用 fit 构造 kd 树")
        x = np.asarray(x, dtype=float)
        if x.shape != (self.X.shape[1],) or not np.isfinite(x).all():
            raise ValueError("x 必须是与训练特征维数一致的有限向量")
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k 必须为正整数")
        best = []
        self._search(self.root, x, k, best)
        return [(float(np.sqrt(-d2)), -i) for d2, i in sorted(best, reverse=True)]

    def _search(self, node, x, k, best):
        if node is None:
            return
        diff = x - self.X[node.idx]
        d2 = float(np.dot(diff, diff))
        entry = (-d2, -node.idx)
        if len(best) < k:
            heapq.heappush(best, entry)
        elif entry > best[0]:
            heapq.heapreplace(best, entry)
        offset = diff[node.axis]
        if offset <= 0:
            near, far = node.left, node.right
        else:
            near, far = node.right, node.left
        self._search(near, x, k, best)
        # 候选未满时不能剪枝；等距时仍要检查另一侧有无更小的样本下标。
        if len(best) < k or offset ** 2 <= -best[0][0]:
            self._search(far, x, k, best)

    def predict(self, X):
        """用 1 近邻标注（演示用）。"""
        if self.y is None:
            raise ValueError("调用 predict 之前须用 fit(X, y) 提供标签")
        X = np.asarray(X, dtype=float)
        return np.array([self.y[self.query(x, 1)[0][1]] for x in X],
                        dtype=self.y.dtype)
