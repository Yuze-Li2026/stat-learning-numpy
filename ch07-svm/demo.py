# -*- coding: utf-8 -*-
"""第7章 支持向量机 demo：书例7.1 + Iris 二分类（线性/RBF 核）。"""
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
from model import SVM                   # noqa: E402


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 《统计学习方法》例7.1：三点线性可分 ----
    Xb = np.array([[3.0, 3.0], [4.0, 3.0], [1.0, 1.0]])
    yb = np.array([1.0, 1.0, -1.0])
    svm = SVM(C=1e6, kernel="linear").fit(Xb, yb)
    print("书例7.1: w =", np.round(svm.w_, 3), " b =", round(svm.b_, 3),
          "（书: w=(0.5,0.5), b=-2）")
    print("书例7.1: 支持向量 =", svm.support_vectors_.tolist(), "（书: x1=(3,3), x3=(1,1)）")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(Xb[yb == 1, 0], Xb[yb == 1, 1], c="tab:red", s=60, marker="o",
               label="正类 (+1)")
    ax.scatter(Xb[yb == -1, 0], Xb[yb == -1, 1], c="tab:blue", s=60, marker="x",
               label="负类 (-1)")
    ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1],
               s=220, facecolors="none", edgecolors="black", label="支持向量")
    x0 = np.array([0.5, 4.5])
    w1, w2 = svm.w_[0], svm.w_[1]
    if abs(w2) > 1e-12:
        ax.plot(x0, -(w1 * x0 + svm.b_) / w2, "k-", label="w·x+b=0")
        ax.plot(x0, -(w1 * x0 + svm.b_ - 1) / w2, "k--", lw=1, label="w·x+b=±1")
        ax.plot(x0, -(w1 * x0 + svm.b_ + 1) / w2, "k--", lw=1)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0.5, 4.0)
    ax.legend(fontsize=8)
    ax.set_title("书例7.1：最大间隔分离超平面")
    fig.savefig("fig/svm_book_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Iris 二分类（versicolor vs virginica，前两特征）----
    X, y, _ = load_iris()
    mask = y != 0
    X2 = X[mask, :2]
    y2 = np.where(y[mask] == 1, 1.0, -1.0)
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X2))
    Xtr, ytr = X2[idx[:70]], y2[idx[:70]]
    Xte, yte = X2[idx[70:]], y2[idx[70:]]

    for kernel, C, gamma in (("linear", 1.0, None), ("rbf", 1.0, 0.5)):
        m = SVM(C=C, kernel=kernel, gamma=gamma).fit(Xtr, ytr)
        acc = float(np.mean(m.predict(Xte) == yte))
        print("Iris SVM kernel=%s 测试准确率=%.3f（支持向量数=%d）"
              % (kernel, acc, len(m.support_vectors_)))
        x0 = np.linspace(X2[:, 0].min() - 0.3, X2[:, 0].max() + 0.3, 160)
        x1 = np.linspace(X2[:, 1].min() - 0.3, X2[:, 1].max() + 0.3, 160)
        g0, g1 = np.meshgrid(x0, x1)
        F = m.decision_function(np.c_[g0.ravel(), g1.ravel()]).reshape(g0.shape)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.contourf(g0, g1, F, levels=np.linspace(F.min(), F.max(), 25),
                    cmap="coolwarm", alpha=0.7)
        ax.contour(g0, g1, F, levels=[0], colors="k", linewidths=1.5)
        margin_levels = [lv for lv in (-1.0, 1.0) if F.min() <= lv <= F.max()]
        if margin_levels:
            ax.contour(g0, g1, F, levels=margin_levels, colors="k",
                       linestyles="--", linewidths=0.8)
        ax.scatter(Xtr[ytr == 1, 0], Xtr[ytr == 1, 1], c="tab:red", s=14,
                   label="versicolor (+1)")
        ax.scatter(Xtr[ytr == -1, 0], Xtr[ytr == -1, 1], c="tab:blue", s=14,
                   label="virginica (-1)")
        ax.scatter(m.support_vectors_[:, 0], m.support_vectors_[:, 1],
                   s=110, facecolors="none", edgecolors="black", label="支持向量")
        ax.legend(fontsize=8)
        ax.set_title("SVM %s 核（acc=%.3f，支持向量 %d）"
                     % (kernel, acc, len(m.support_vectors_)))
        fig.savefig("fig/svm_iris_%s.png" % kernel, dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
