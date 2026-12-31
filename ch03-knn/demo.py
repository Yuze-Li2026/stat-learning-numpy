# -*- coding: utf-8 -*-
"""第3章 k 近邻法 demo：Iris 分类、k 值选择、kd 树划分可视化。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 引入 common

import numpy as np

from common.plotting import figure_dir, plt  # noqa: E402

from common.datasets import load_iris   # noqa: E402
from model import KNN, KDTree           # noqa: E402


def draw_partition(ax, node, X, bbox, depth=0, max_depth=7):
    """递归绘制 kd 树的二维空间划分线。"""
    if node is None or depth >= max_depth:
        return
    xmin, xmax, ymin, ymax = bbox
    p = X[node.idx]
    if node.axis == 0:
        ax.plot([p[0], p[0]], [ymin, ymax], color="gray", lw=0.6, alpha=0.6)
        draw_partition(ax, node.left, X, (xmin, p[0], ymin, ymax), depth + 1, max_depth)
        draw_partition(ax, node.right, X, (p[0], xmax, ymin, ymax), depth + 1, max_depth)
    else:
        ax.plot([xmin, xmax], [p[1], p[1]], color="gray", lw=0.6, alpha=0.6)
        draw_partition(ax, node.left, X, (xmin, xmax, ymin, p[1]), depth + 1, max_depth)
        draw_partition(ax, node.right, X, (xmin, xmax, p[1], ymax), depth + 1, max_depth)


def main():
    fig_dir = figure_dir(__file__)
    X, y, names = load_iris()
    X = X[:, :2]
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    Xtr, ytr = X[idx[:100]], y[idx[:100]]
    Xte, yte = X[idx[100:]], y[idx[100:]]

    # ---- 1) 决策区域：k=1 与 k=10 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, k in zip(axes, (1, 10)):
        knn = KNN(k=k, p=2).fit(Xtr, ytr)
        acc = float(np.mean(knn.predict(Xtr) == ytr))
        x0 = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 140)
        x1 = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 140)
        g0, g1 = np.meshgrid(x0, x1)
        Z = knn.predict(np.c_[g0.ravel(), g1.ravel()]).reshape(g0.shape)
        ax.contourf(g0, g1, Z, levels=[-0.5, 0.5, 1.5, 2.5],
                    colors=["#ffcccc", "#ccffcc", "#ccccff"], alpha=0.6)
        for c, lab in zip((0, 1, 2), names):
            ax.scatter(Xtr[ytr == c, 0], Xtr[ytr == c, 1], s=12, label=lab)
        ax.set_title("k=%d，训练准确率=%.2f" % (k, acc))
        ax.legend(fontsize=8)
    fig.suptitle("k 近邻决策区域（Iris 前两特征，100 个训练样本）")
    fig.savefig(str(fig_dir / "knn_decision_regions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 2) 不同 k 的准确率 ----
    ks = list(range(1, 16))
    Xfit, yfit = Xtr[:70], ytr[:70]
    Xval, yval = Xtr[70:], ytr[70:]
    accs = [float(np.mean(KNN(k=k).fit(Xfit, yfit).predict(Xval) == yval)) for k in ks]
    chosen = ks[int(np.argmax(accs))]  # ties favor smaller k
    test_acc = float(np.mean(KNN(k=chosen).fit(Xtr, ytr).predict(Xte) == yte))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, accs, "o-")
    ax.set_xlabel("k")
    ax.set_ylabel("验证准确率")
    ax.set_title("k 值选择对准确率的影响")
    fig.savefig(str(fig_dir / "knn_k_accuracy.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 3) kd 树划分 + 与暴力搜索一致性检验 ----
    tree = KDTree().fit(Xtr, ytr)
    ok = 0
    for i in range(len(Xte)):
        d2 = np.sum((Xtr - Xte[i]) ** 2, axis=1)
        brute = int(np.argmin(d2))
        d, j = tree.query(Xte[i], 1)[0]
        if d2[j] == d2[brute]:                 # 等距并列视为一致
            ok += 1
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c, lab in zip((0, 1, 2), names):
        ax.scatter(Xtr[ytr == c, 0], Xtr[ytr == c, 1], s=14, label=lab)
    draw_partition(ax, tree.root, Xtr,
                   (Xtr[:, 0].min(), Xtr[:, 0].max(),
                    Xtr[:, 1].min(), Xtr[:, 1].max()))
    ax.set_title("kd 树空间划分（训练集前两特征，深度≤7）")
    ax.legend(fontsize=8)
    fig.savefig(str(fig_dir / "kd_tree_partition.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("kNN 验证选择 k=%d，验证准确率=%.3f，最终测试准确率=%.3f" % (chosen, max(accs), test_acc))
    print("kd 树最近邻与暴力搜索一致率: %d/%d" % (ok, len(Xte)))


if __name__ == "__main__":
    main()
