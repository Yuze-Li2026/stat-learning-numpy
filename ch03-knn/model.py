# -*- coding: utf-8 -*-
"""第3章 k 近邻法：kNN 与 kd 树（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第3章。
"""
import numpy as np


def _minkowski(X, x, p=2):
    """闵可夫斯基距离（书式3.1），p=2 为欧氏距离。"""
    return np.sum(np.abs(X - x) ** p, axis=1) ** (1.0 / p)


class KNN(object):
    """k 近邻分类器：多数表决决策规则（书3.2.2）。

    参数：k 近邻数；p 距离阶数。
    """

    def __init__(self, k=3, p=2):
        self.k = k
        self.p = p

    def fit(self, X, y):
        """惰性学习：仅保存训练样本。"""
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        return self

    def predict(self, X):
        """对每个查询点找 k 近邻并多数表决。"""
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X), dtype=self.y_.dtype)
        for i in range(len(X)):
            d = _minkowski(self.X_, X[i], self.p)
            idx = np.argsort(d)[:self.k]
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
        rng = np.random.RandomState(42)          # 保持统一接口的随机种子约定
        self.X = np.asarray(X, dtype=float)
        self.y = None if y is None else np.asarray(y)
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
        x = np.asarray(x, dtype=float)
        best = []
        self._search(self.root, x, k, best)
        best.sort()
        return [(d, i) for d, i in best[:k]]

    def _search(self, node, x, k, best):
        if node is None:
            return
        d = float(np.sqrt(np.sum((self.X[node.idx] - x) ** 2)))
        if len(best) < k:
            best.append((d, node.idx))
        else:
            worst = max(best, key=lambda t: t[0])
            if d < worst[0]:
                best.remove(worst)
                best.append((d, node.idx))
        axis = node.axis
        if x[axis] <= self.X[node.idx, axis]:
            near, far = node.left, node.right
        else:
            near, far = node.right, node.left
        self._search(near, x, k, best)
        worst_d = max(t[0] for t in best)
        # 书3.3.2：若与切分超平面距离小于当前最近距离，则另一子树可能存在更近点
        if abs(x[axis] - self.X[node.idx, axis]) < worst_d:
            self._search(far, x, k, best)

    def predict(self, X):
        """用 1 近邻标注（演示用）。"""
        X = np.asarray(X, dtype=float)
        return np.array([self.y[self.query(x, 1)[0][1]] for x in X])
