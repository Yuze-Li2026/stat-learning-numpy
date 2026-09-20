# -*- coding: utf-8 -*-
"""第14章 聚类方法 demo：Iris（KMeans/AGNES）+ moons（KMeans vs DBSCAN）。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 引入 common

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from common.datasets import load_iris          # noqa: E402
from model import KMeans, Agnes, Dbscan        # noqa: E402


def make_moons(n=200, noise=0.06):
    """numpy 生成双半环数据（禁止 sklearn）。"""
    rng = np.random.RandomState(42)
    t = rng.rand(n) * np.pi
    upper = np.c_[np.cos(t), np.sin(t)]
    lower = np.c_[1.0 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([upper, lower]) + rng.randn(2 * n, 2) * noise
    y = np.array([0] * n + [1] * n)
    return X, y


def draw_dendrogram(ax, merge_history, n):
    """用 matplotlib 线段绘制 AGNES 聚类树。"""
    pos = {i: float(i) for i in range(n)}
    order = list(range(n))

    def leaves_of(c, clusters):
        return clusters[c]

    clusters = {i: [i] for i in range(n)}
    for a, b, dist, size in merge_history:
        la = clusters[a]
        lb = clusters[b]
        xa = np.mean([pos[m] for m in la])
        xb = np.mean([pos[m] for m in lb])
        ax.plot([xa, xa], [0, dist], color="gray", lw=0.6)
        ax.plot([xb, xb], [0, dist], color="gray", lw=0.6)
        ax.plot([xa, xb], [dist, dist], color="tab:blue", lw=1.0)
        clusters[a] = la + lb
        del clusters[b]
        for m in la + lb:
            pos[m] = (xa + xb) / 2.0
    ax.set_xlabel("样本")
    ax.set_ylabel("类平均距离")
    ax.set_title("AGNES 层次聚类树状图（类平均距离，书14.2）")


def main():
    os.makedirs("fig", exist_ok=True)
    X, y, names = load_iris()
    X = X[:, :2]

    # ---- KMeans（书14.3）----
    km = KMeans(n_clusters=3).fit(X)
    perm = {}
    for k in range(3):
        vals, counts = np.unique(y[km.labels_ == k], return_counts=True)
        perm[k] = vals[np.argmax(counts)]
    purity = float(np.mean(np.array([perm[k] for k in km.labels_]) == y))
    print("Iris KMeans（K=3）对齐纯度=%.3f" % purity)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    for k in range(3):
        ax.scatter(X[km.labels_ == k, 0], X[km.labels_ == k, 1], s=12,
                   label="簇 %d" % k)
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], s=200,
               marker="*", c="black", label="质心")
    ax.set_title("KMeans 聚类（纯度=%.3f）" % purity)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(km.inertia_history_)
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("平方距离和（惯性）")
    ax.set_title("KMeans 损失收敛")
    fig.savefig("fig/kmeans_iris.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- AGNES 层次聚类（书14.2）----
    ag = Agnes().fit(X)
    lab3 = ag.predict(n_clusters=3)
    perm2 = {}
    for k in range(3):
        vals, counts = np.unique(y[lab3 == k], return_counts=True)
        perm2[k] = vals[np.argmax(counts)]
    purity2 = float(np.mean(np.array([perm2[k] for k in lab3]) == y))
    print("Iris AGNES（3 簇截断）对齐纯度=%.3f" % purity2)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    draw_dendrogram(ax, ag.merge_history_, len(X))
    fig.savefig("fig/agnes_dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- moons：KMeans vs DBSCAN ----
    Xm, ym = make_moons()
    km2 = KMeans(n_clusters=2).fit(Xm)
    db = Dbscan(eps=0.18, min_samples=5).fit(Xm)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, lab, tt in zip(axes, (km2.labels_, db.labels_),
                           ("KMeans（K=2）", "DBSCAN（eps=0.18）")):
        noise = lab == -1
        ax.scatter(Xm[noise, 0], Xm[noise, 1], c="gray", s=8, label="噪声")
        for c in np.unique(lab[~noise]):
            ax.scatter(Xm[lab == c, 0], Xm[lab == c, 1], s=8, label="簇 %d" % c)
        ax.set_title(tt)
        ax.legend(fontsize=8)
    fig.suptitle("双半环数据：KMeans 无法分开，DBSCAN 按密度正确分离")
    fig.savefig("fig/kmeans_moons.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
