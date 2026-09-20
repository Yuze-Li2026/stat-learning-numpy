# -*- coding: utf-8 -*-
"""第9章 EM 算法 demo：三硬币模型（书例9.1）+ Iris 高斯混合模型。"""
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

from common.datasets import load_iris        # noqa: E402
from model import ThreeCoinEM, GaussianMixture  # noqa: E402


def plot_ellipse(ax, mean, cov, scale=2.0, **kw):
    """绘制高斯分量协方差椭圆（scale 倍标准差）。"""
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.linspace(0, 2.0 * np.pi, 120)
    pts = np.c_[np.cos(theta), np.sin(theta)] * (scale * np.sqrt(vals))
    pts = np.dot(pts, vecs.T) + mean
    ax.plot(pts[:, 0], pts[:, 1], **kw)


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 《统计学习方法》例9.1：三硬币模型 ----
    Y = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    em = ThreeCoinEM(pi0=0.5, p0=0.5, q0=0.5).fit(Y)
    hist = em.history_
    print("书例9.1 三硬币模型 EM 迭代：")
    for it in range(len(hist)):
        pi, p, q = hist[it]
        print("  iter=%d: pi=%.4f p=%.4f q=%.4f" % (it, pi, p, q))
    print("  收敛值 pi=%.2f p=%.2f q=%.2f（书: pi=0.5, p=0.6, q=0.6）"
          % (em.pi_, em.p_, em.q_))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(hist[:, 0], "-o", ms=3, label="pi")
    ax.plot(hist[:, 1], "-s", ms=3, label="p")
    ax.plot(hist[:, 2], "-^", ms=3, label="q")
    ax.set_xlabel("EM 迭代次数")
    ax.set_ylabel("参数估计")
    ax.legend()
    ax.set_title("三硬币模型 EM 迭代轨迹（书例9.1）")
    fig.savefig("fig/em_three_coins.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Iris：高斯混合模型聚类 ----
    X, y, names = load_iris()
    X = X[:, :2]
    gm = GaussianMixture(n_components=3).fit(X)
    lab = gm.predict(X)
    # 簇与真实类别的对齐（多数表决）
    perm = {}
    for k in range(3):
        vals, counts = np.unique(y[lab == k], return_counts=True)
        perm[k] = vals[np.argmax(counts)]
    purity = float(np.mean(np.array([perm[k] for k in lab]) == y))
    print("Iris GMM（K=3，前两特征）对数似然=%.3f，对齐纯度=%.3f"
          % (gm.loglik_history_[-1], purity))

    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = ["#ff9999", "#99ff99", "#9999ff"]
    for k in range(3):
        ax.scatter(X[lab == k, 0], X[lab == k, 1], s=12, c=colors[k],
                   label="簇 %d" % k)
        plot_ellipse(ax, gm.means_[k], gm.covs_[k], color=colors[k], lw=2)
    ax.set_title("GMM 聚类结果（Iris 前两特征，纯度=%.3f）" % purity)
    ax.legend(fontsize=8)
    fig.savefig("fig/em_gmm_iris.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(gm.loglik_history_)
    ax.set_xlabel("EM 迭代次数")
    ax.set_ylabel("对数似然")
    ax.set_title("GMM 对数似然单调上升收敛")
    fig.savefig("fig/em_loglik.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
