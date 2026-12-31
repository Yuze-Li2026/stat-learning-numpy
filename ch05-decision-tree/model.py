# -*- coding: utf-8 -*-
"""第5章 决策树（纯 NumPy 实现）：ID3 / C4.5 / CART。

参考：《统计学习方法》(第2版) 第5章。
"""
import numpy as np


class _Node(object):
    """决策树结点。

    - ID3/C4.5：children 为 {特征取值: 子结点}；
    - CART：left/right 二叉子树（thr 为数值阈值，value 为类别特征切分值）；
    - leaf 为叶结点类别（分类）或均值（回归），None 表示内部结点。
    """

    def __init__(self):
        self.feat = None
        self.children = None
        self.thr = None
        self.value = None
        self.left = None
        self.right = None
        self.leaf = None
        self.n = 0
        self.dist = None
        self.lbl_l = None
        self.lbl_r = None


def _entropy(y):
    """熵 H(D)（书式5.5）。"""
    p = np.bincount(y) / float(len(y))
    p = p[p > 0]
    return -float(np.sum(p * np.log2(p)))


def _gini(y):
    """基尼指数（书式5.23）。"""
    p = np.bincount(y) / float(len(y))
    return 1.0 - float(np.sum(p * p))


def _majority(y):
    return int(np.argmax(np.bincount(y)))


def _split_threshold(left, right):
    """求分割阈值，相邻浮点数的中点舍入到右端时改用左端。"""
    midpoint = 0.5 * left + 0.5 * right
    return midpoint if midpoint < right else left


class ID3Tree(object):
    """ID3：以信息增益选择特征（书5.2.2，算法5.2）。特征须为离散取值。"""

    def __init__(self, max_depth=10, min_samples_split=2, eps=0.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.eps = eps

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or not len(X) or y.shape != (len(X),):
            raise ValueError("X 必须为非空二维数组，y 必须为每个样本提供标签")
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.root_ = self._build(X, encoded, list(range(X.shape[1])), 0)
        return self

    def _info_gain(self, X, y, j):
        h = _entropy(y)
        vals, counts = np.unique(X[:, j], return_counts=True)
        cond = 0.0
        for v, c in zip(vals, counts):
            cond += (c / float(len(y))) * _entropy(y[X[:, j] == v])
        return h - cond                       # 书式5.6：g(D,A)=H(D)-H(D|A)

    def _build(self, X, y, feats, depth):
        node = _Node()
        node.n = len(y)
        node.dist = np.bincount(y, minlength=len(self.classes_)) / float(len(y))
        if depth >= self.max_depth or len(np.unique(y)) == 1 \
                or len(feats) == 0 or len(y) < self.min_samples_split:
            node.leaf = _majority(y)
            return node
        gains = [self._info_gain(X, y, j) for j in feats]
        j_best = feats[int(np.argmax(gains))]
        if gains[int(np.argmax(gains))] <= self.eps:
            node.leaf = _majority(y)
            return node
        node.feat = j_best
        node.children = {}
        for v in np.unique(X[:, j_best]):
            m = X[:, j_best] == v
            node.children[v] = self._build(
                X[m], y[m], [f for f in feats if f != j_best], depth + 1)
        return node

    def predict(self, X):
        X = np.asarray(X)
        out = []
        for row in X:
            node = self.root_
            while node.leaf is None:
                child = node.children.get(row[node.feat])
                if child is None:
                    break
                node = child
            out.append(node.leaf if node.leaf is not None else int(np.argmax(node.dist)))
        return self.classes_[np.asarray(out, dtype=int)]


class C45Tree(ID3Tree):
    """C4.5：信息增益比（书式5.10）；在增益高于均值的特征中选增益比最大者（书算法5.3）。"""

    def _build(self, X, y, feats, depth):
        node = _Node()
        node.n = len(y)
        node.dist = np.bincount(y, minlength=len(self.classes_)) / float(len(y))
        if depth >= self.max_depth or len(np.unique(y)) == 1 \
                or len(feats) == 0 or len(y) < self.min_samples_split:
            node.leaf = _majority(y)
            return node
        gains = np.array([self._info_gain(X, y, j) for j in feats])
        cand = np.where(gains > gains.mean())[0]          # 书算法5.3：增益高于均值
        if len(cand) == 0:
            cand = np.arange(len(feats))
        ratios = []
        for j in cand:
            vals, counts = np.unique(X[:, feats[j]], return_counts=True)
            ha = _entropy(np.repeat(np.arange(len(vals)), counts))   # 书式5.9 H_A(D)
            ratios.append(gains[j] / max(ha, 1e-300))
        best_index = int(np.argmax(ratios))
        best = cand[best_index]
        if ratios[best_index] <= self.eps:
            node.leaf = _majority(y)
            return node
        j_best = feats[best]
        node.feat = j_best
        node.children = {}
        for v in np.unique(X[:, j_best]):
            m = X[:, j_best] == v
            node.children[v] = self._build(
                X[m], y[m], [f for f in feats if f != j_best], depth + 1)
        return node


class CARTClassifier(object):
    """CART 分类树：基尼指数（书式5.24，算法5.6）。

    categorical：每特征是否为离散取值（离散特征按“取值=v”二分割，
    连续特征按数值阈值 x<=thr 二分割）。
    """

    def __init__(self, max_depth=10, min_samples_split=2, categorical=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.categorical = categorical

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        if X.ndim != 2 or not len(X) or y.shape != (len(X),):
            raise ValueError("X 必须为非空二维数组，y 必须为每个样本提供标签")
        if self.categorical is not None and len(self.categorical) != X.shape[1]:
            raise ValueError("categorical 的长度必须与特征数量一致")
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.categorical_ = ([False] * X.shape[1] if self.categorical is None
                             else list(self.categorical))
        self.n_features_in_ = X.shape[1]
        for j, discrete in enumerate(self.categorical_):
            if not discrete and not np.all(np.isfinite(np.asarray(X[:, j], dtype=float))):
                raise ValueError("continuous features must be finite numbers")
        self.root_ = self._build(X, encoded, 0)
        return self

    def _best_split(self, X, y):
        best = (np.inf, None, None, None)     # (gini, feat, thr/value, 左子集mask)
        for j in range(X.shape[1]):
            if self.categorical_[j]:
                for v in np.unique(X[:, j]):
                    m = X[:, j] == v
                    if not m.any() or m.all():
                        continue
                    g = (len(y[m]) * _gini(y[m]) + len(y[~m]) * _gini(y[~m])) / len(y)
                    if g < best[0]:
                        best = (g, j, v, m)
            else:
                column = np.asarray(X[:, j], dtype=float)
                xs = np.sort(column)
                for i in range(len(xs) - 1):
                    if xs[i] == xs[i + 1]:
                        continue
                    thr = _split_threshold(xs[i], xs[i + 1])
                    m = column <= thr
                    if not m.any() or m.all():
                        continue
                    g = (len(y[m]) * _gini(y[m]) + len(y[~m]) * _gini(y[~m])) / len(y)
                    if g < best[0]:
                        best = (g, j, thr, m)
        return best

    def _build(self, X, y, depth):
        node = _Node()
        node.n = len(y)
        node.dist = np.bincount(y, minlength=len(self.classes_)) / float(len(y))
        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < self.min_samples_split:
            node.leaf = _majority(y)
            return node
        g, j, v, m = self._best_split(X, y)
        if j is None:
            node.leaf = _majority(y)
            return node
        node.feat = j
        if self.categorical_[j]:
            node.value = v
            node.lbl_l = "x%d=%s" % (j, v)
            node.lbl_r = "x%d!=%s" % (j, v)
        else:
            node.thr = v
            node.lbl_l = "x%d<=%.3g" % (j, v)
            node.lbl_r = "x%d>%.3g" % (j, v)
        node.left = self._build(X[m], y[m], depth + 1)
        node.right = self._build(X[~m], y[~m], depth + 1)
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=object)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("prediction shape must match training features")
        out = []
        for row in X:
            node = self.root_
            while node.leaf is None:
                if self.categorical_[node.feat]:
                    go_left = (row[node.feat] == node.value)
                else:
                    val = float(row[node.feat])
                    if not np.isfinite(val):
                        raise ValueError("continuous features must be finite numbers")
                    go_left = val <= node.thr
                node = node.left if go_left else node.right
            out.append(node.leaf)
        return self.classes_[np.asarray(out, dtype=int)]


class CARTRegressor(object):
    """CART 回归树：平方误差最小（书式5.21，算法5.7）。"""

    def __init__(self, max_depth=10, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or not len(X) or y.shape != (len(X),):
            raise ValueError("X 必须为非空二维数组，y 必须为每个样本提供目标值")
        self.root_ = self._build(X, y, 0)
        return self

    def _best_split(self, X, y):
        best = (np.inf, None, None, 0.0, 0.0)  # (err, feat, thr, c1, c2)
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j])
            xs = X[order, j]
            for i in range(len(xs) - 1):
                if xs[i] == xs[i + 1]:
                    continue
                thr = _split_threshold(xs[i], xs[i + 1])
                m = X[:, j] <= thr
                if not m.any() or m.all():
                    continue
                c1 = np.mean(y[m])
                c2 = np.mean(y[~m])
                err = np.sum((y[m] - c1) ** 2) + np.sum((y[~m] - c2) ** 2)  # 书式5.21
                if err < best[0]:
                    best = (err, j, thr, c1, c2)
        return best

    def _build(self, X, y, depth):
        node = _Node()
        node.n = len(y)
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            node.leaf = float(np.mean(y))
            return node
        err, j, thr, c1, c2 = self._best_split(X, y)
        if j is None:
            node.leaf = float(np.mean(y))
            return node
        node.feat = j
        node.thr = thr
        node.lbl_l = "x%d<=%.3g" % (j, thr)
        node.lbl_r = "x%d>%.3g" % (j, thr)
        m = X[:, j] <= thr
        node.left = self._build(X[m], y[m], depth + 1)
        node.right = self._build(X[~m], y[~m], depth + 1)
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = []
        for row in X:
            node = self.root_
            while node.leaf is None:
                node = node.left if row[node.feat] <= node.thr else node.right
            out.append(node.leaf)
        return np.array(out)
