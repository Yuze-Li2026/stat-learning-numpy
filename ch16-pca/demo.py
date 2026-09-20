# -*- coding: utf-8 -*-
"""第16章 主成分分析 demo：Iris 降维、方差解释率与重构误差。"""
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

from common.datasets import load_iris   # noqa: E402
from model import PCA                   # noqa: E402


def main():
    os.makedirs("fig", exist_ok=True)
    X, y, names = load_iris()
    mu, sd = X.mean(axis=0), X.std(axis=0)
    Xs = (X - mu) / sd                   # 标准化

    # ---- 前两主成分投影 ----
    pca = PCA(n_components=2).fit(Xs)
    Z = pca.transform(Xs)
    print("Iris 各主成分解释方差比例:", np.round(pca.explained_variance_ratio_, 4))
    print("  前两主成分累计解释方差=%.3f"
          % float(pca.explained_variance_ratio_[:2].sum()))

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c, lab in zip((0, 1, 2), names):
        ax.scatter(Z[y == c, 0], Z[y == c, 1], s=14, label=lab)
    ax.set_xlabel("第1主成分（解释 %.1f%%）"
                  % (100 * pca.explained_variance_ratio_[0]))
    ax.set_ylabel("第2主成分（解释 %.1f%%）"
                  % (100 * pca.explained_variance_ratio_[1]))
    ax.legend()
    ax.set_title("Iris 前两主成分投影（书16.2 样本主成分）")
    fig.savefig("fig/pca_iris_2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 方差解释率 ----
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    xpos = np.arange(4)
    ax.bar(xpos, pca.explained_variance_ratio_, 0.5, label="各主成分")
    ax.plot(xpos, np.cumsum(pca.explained_variance_ratio_), "r-o",
            label="累计解释方差")
    ax.set_xticks(xpos)
    ax.set_xticklabels(["PC1", "PC2", "PC3", "PC4"])
    ax.set_ylabel("解释方差比例")
    ax.legend()
    ax.set_title("主成分方差解释率与累计曲线")
    fig.savefig("fig/pca_explained_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 重构误差随维度变化 ----
    mses = []
    for k in range(1, 5):
        pk = PCA(n_components=k).fit(Xs)
        rec = pk.inverse_transform(pk.transform(Xs))
        mses.append(float(np.mean(np.sum((rec - Xs) ** 2, axis=1))))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(range(1, 5), mses, "o-")
    ax.set_xlabel("主成分个数 k")
    ax.set_ylabel("重构均方误差")
    ax.set_title("PCA 重构误差随维度下降")
    fig.savefig("fig/pca_reconstruction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
