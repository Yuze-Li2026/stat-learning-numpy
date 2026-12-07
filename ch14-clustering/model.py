# -*- coding: utf-8 -*-
"""第14章 聚类方法（纯 NumPy 实现）：KMeans / AGNES / DBSCAN。

参考：《统计学习方法》(第2版) 第14章。
"""
import numpy as np


def _center_distances(X, centers):
    return np.array([np.sum((X - center) ** 2, axis=1)
                     for center in centers]).T


class KMeans(object):
    """k 均值聚类（书14.3）：最小化样本到簇质心的平方距离和。

    初始化用 k-means++（D² 加权采样）；迭代交替分配簇与更新质心。
    """

    def __init__(self, n_clusters=3, n_iter=200, tol=1e-6):
        self.n_clusters = n_clusters
        self.n_iter = n_iter
        self.tol = tol

    def fit(self, X, y=None):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
            raise ValueError("X 必须是非空且有限的二维数组")
        n = len(X)
        if (not isinstance(self.n_clusters, (int, np.integer))
                or not 1 <= self.n_clusters <= n):
            raise ValueError("n_clusters 必须是 1 到样本数之间的整数")
        if self.n_iter < 1:
            raise ValueError("n_iter 必须至少为 1")
        centers = np.empty((self.n_clusters, X.shape[1]))
        first = rng.randint(n)
        centers[0] = X[first]
        remaining = np.ones(n, dtype=bool)
        remaining[first] = False
        nearest = np.sum((X - centers[0]) ** 2, axis=1)
        for k in range(1, self.n_clusters):  # k-means++ 初始化
            total = nearest.sum()
            index = (rng.choice(n, p=nearest / total) if total > 0
                     else rng.choice(np.flatnonzero(remaining)))
            centers[k] = X[index]
            remaining[index] = False
            nearest = np.minimum(nearest, np.sum((X - centers[k]) ** 2, axis=1))
        self.inertia_history_ = []
        for _ in range(self.n_iter):
            d2 = _center_distances(X, centers)
            lab = np.argmin(d2, axis=1)
            self.inertia_history_.append(float(d2.min(axis=1).sum()))
            new_centers = centers.copy()
            for k in range(self.n_clusters):
                members = lab == k
                if members.any():
                    new_centers[k] = X[members].mean(axis=0)
            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers
            if shift < self.tol:
                break
        self.cluster_centers_ = centers
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        d2 = _center_distances(X, self.cluster_centers_)
        return np.argmin(d2, axis=1)


class Agnes(object):
    """AGNES 层次聚类（书14.2）：自底向上，类平均距离（书式14.4）。"""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        rng = np.random.RandomState(42)        # 接口约定
        X = np.asarray(X, dtype=float)
        n = len(X)
        D = np.sqrt(_center_distances(X, X))
        np.fill_diagonal(D, np.inf)
        sizes = np.ones(n)
        active = list(range(n))
        self.merge_history_ = []               # (簇a, 簇b, 合并距离, 新簇大小)
        while len(active) > 1:
            sub = D[np.ix_(active, active)]
            ia, ib = np.unravel_index(np.argmin(sub), sub.shape)
            a, b = active[ia], active[ib]
            if a > b:
                a, b = b, a
            self.merge_history_.append(
                (int(a), int(b), float(D[a, b]), int(sizes[a] + sizes[b])))
            others = [c for c in active if c != a and c != b]
            D[a, others] = D[others, a] = (sizes[a] * D[a, others]
                                          + sizes[b] * D[b, others]) / (sizes[a] + sizes[b])
            sizes[a] += sizes[b]
            active.remove(b)
        self.X_ = X
        self.n_ = n
        return self

    def _cluster_map(self, n_clusters):
        """按合并历史回溯，返回每个样本的簇标签（并查集回放）。"""
        clusters = {i: {i} for i in range(self.n_)}
        for a, b, _, _ in self.merge_history_:
            if len(clusters) == n_clusters:
                break
            clusters[a] |= clusters[b]
            del clusters[b]
        labels = np.zeros(self.n_, dtype=int)
        for cid, members in enumerate(clusters.values()):
            for m in members:
                labels[m] = cid
        return labels

    def predict(self, X=None, n_clusters=2):
        """返回训练样本在 n_clusters 截断下的簇标签。"""
        return self._cluster_map(n_clusters)


class Dbscan(object):
    """DBSCAN 密度聚类（书14.2.4 提及的密度聚类扩展）：eps 邻域 + 核心点扩张。"""

    def __init__(self, eps=0.3, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X, y=None):
        rng = np.random.RandomState(42)
        X = np.asarray(X, dtype=float)
        n = len(X)
        D = _center_distances(X, X)
        neighbors = [set(np.where(D[i] <= self.eps ** 2)[0]) for i in range(n)]
        labels = np.full(n, -1, dtype=int)
        cid = 0
        for i in range(n):
            if labels[i] != -1 or len(neighbors[i]) < self.min_samples:
                continue
            labels[i] = cid
            seeds = set(neighbors[i])
            while seeds:
                q = seeds.pop()
                if labels[q] == -1:
                    labels[q] = cid
                    if len(neighbors[q]) >= self.min_samples:
                        seeds |= neighbors[q]
            cid += 1
        self.labels_ = labels
        return self

    def predict(self, X):
        """返回训练样本标签（DBSCAN 对训练集直接标注）。"""
        return self.labels_
