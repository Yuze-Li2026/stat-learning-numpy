# -*- coding: utf-8 -*-
"""第5章 决策树 demo：书表5.1 贷款数据（ID3/C4.5/CART）+ Iris（CART）+ 书例5.2 回归树。"""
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

from common.datasets import load_iris                                 # noqa: E402
from model import ID3Tree, C45Tree, CARTClassifier, CARTRegressor    # noqa: E402

FEAT_NAMES = ["年龄", "有工作", "有自己的房子", "信贷情况"]
CLASS_NAMES = ["否", "是"]


def book_table_5_1():
    """《统计学习方法》表5.1 贷款申请样本数据（离散编码）。"""
    a1 = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]   # 年龄: 青年0 中年1 老年2
    a2 = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0]   # 有工作: 否0 是1
    a3 = [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]   # 有房子: 否0 是1
    a4 = [0, 1, 1, 0, 0, 0, 1, 1, 2, 2, 2, 1, 1, 2, 0]   # 信贷: 一般0 好1 非常好2
    y = [0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0]    # 类别: 否0 是1
    return np.c_[a1, a2, a3, a4], np.array(y)


def _iter_children(node):
    if node.children is not None:
        return [(str(k), ch) for k, ch in sorted(node.children.items())]
    if node.left is not None or node.right is not None:
        return [(node.lbl_l, node.left), (node.lbl_r, node.right)]
    return []


def draw_tree(ax, node, feat_names, class_names):
    """用 matplotlib 文本框+连线递归绘制决策树。"""
    xs = {}
    cnt = [0]

    def place(n, depth):
        y = 1.0 - 0.22 * depth
        kids = _iter_children(n)
        if not kids:
            xs[id(n)] = (float(cnt[0]), y)
            cnt[0] += 1
        else:
            for _, ch in kids:
                place(ch, depth + 1)
            xs[id(n)] = (float(np.mean([xs[id(ch)][0] for _, ch in kids])), y)

    place(node, 0)

    def draw(n):
        x, y = xs[id(n)]
        if n.leaf is not None:
            ax.text(x, y, "%s\n(n=%d)" % (class_names[n.leaf], n.n),
                    ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.35", fc="#e8f4e8", ec="gray"))
            return
        ax.text(x, y, feat_names[n.feat], ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", fc="#dbe9ff", ec="gray"))
        for lbl, ch in _iter_children(n):
            cx, cy = xs[id(ch)]
            ax.plot([x, cx], [y, cy], "k-", lw=0.8)
            ax.text((x + cx) / 2.0, (y + cy) / 2.0, lbl, fontsize=8,
                    color="tab:red", ha="center", va="bottom")
            draw(ch)

    draw(node)
    ax.set_xlim(-0.9, max(cnt[0] - 0.1, 0.9))
    ax.set_ylim(-0.08, 1.08)
    ax.axis("off")


def main():
    os.makedirs("fig", exist_ok=True)
    Xb, yb = book_table_5_1()

    # ---- 特征选择指标（与书中表5.1 例5.1/5.2 对照）----
    probe = ID3Tree().fit(Xb, yb)
    gains = [probe._info_gain(Xb, yb, j) for j in range(4)]
    ratios = []
    for j in range(4):
        vals, counts = np.unique(Xb[:, j], return_counts=True)
        ha = -np.sum((counts / 15.0) * np.log2(counts / 15.0))
        ratios.append(gains[j] / max(ha, 1e-300))
    print("信息增益  :", ["%.3f" % g for g in gains], "（书: 0.083 0.324 0.420 0.363）")
    print("信息增益比:", ["%.3f" % r for r in ratios], "（书: 0.052 0.232 0.432 0.232）")

    # ---- ID3 / C4.5 / CART 树 + 训练准确率 ----
    trees = [("ID3", ID3Tree().fit(Xb, yb)),
             ("C4.5", C45Tree().fit(Xb, yb)),
             ("CART", CARTClassifier(categorical=[True] * 4).fit(Xb, yb))]
    for name, t in trees:
        acc = float(np.mean(t.predict(Xb) == yb))
        print("%s 树在表5.1 上训练准确率=%.3f" % (name, acc))

    fig, ax = plt.subplots(figsize=(9, 5))
    draw_tree(ax, trees[0][1].root_, FEAT_NAMES, CLASS_NAMES)
    ax.set_title("ID3 决策树（书表5.1，根结点特征：有自己的房子）")
    fig.savefig("fig/tree_loan_id3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    draw_tree(ax, trees[1][1].root_, FEAT_NAMES, CLASS_NAMES)
    ax.set_title("C4.5 决策树（书表5.1）")
    fig.savefig("fig/tree_loan_c45.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    draw_tree(ax, trees[2][1].root_, FEAT_NAMES, CLASS_NAMES)
    ax.set_title("CART 分类树（书表5.1）")
    fig.savefig("fig/tree_loan_cart.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 特征选择指标条形图 ----
    fig, ax = plt.subplots(figsize=(7, 4))
    xpos = np.arange(4)
    b1 = ax.bar(xpos - 0.2, gains, 0.4, label="信息增益 g(D,A)")
    b2 = ax.bar(xpos + 0.2, ratios, 0.4, label="信息增益比 gR(D,A)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), "%.3f" % b.get_height(),
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(FEAT_NAMES)
    ax.legend()
    ax.set_title("特征选择指标（书表5.1）")
    fig.savefig("fig/tree_gain_compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Iris：CART 分类 ----
    X, y, names = load_iris()
    X = X[:, :2]
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    Xtr, ytr = X[idx[:100]], y[idx[:100]]
    Xte, yte = X[idx[100:]], y[idx[100:]]
    cart = CARTClassifier(max_depth=5, categorical=[False, False]).fit(Xtr, ytr)
    acc = float(np.mean(cart.predict(Xte) == yte))
    print("Iris CART（前两特征，深度≤5）测试准确率=%.3f" % acc)
    x0 = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 160)
    x1 = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 160)
    g0, g1 = np.meshgrid(x0, x1)
    Z = cart.predict(np.c_[g0.ravel(), g1.ravel()]).reshape(g0.shape)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.contourf(g0, g1, Z, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=["#ffcccc", "#ccffcc", "#ccccff"], alpha=0.6)
    for c, lab in zip((0, 1, 2), names):
        ax.scatter(Xtr[ytr == c, 0], Xtr[ytr == c, 1], s=12, label=lab)
    ax.legend(fontsize=8)
    ax.set_title("CART 决策区域（Iris 前两特征，acc=%.3f）" % acc)
    fig.savefig("fig/tree_iris_cart.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 《统计学习方法》例5.2：CART 回归树 ----
    xr = np.arange(1, 11, dtype=float).reshape(-1, 1)
    yr = np.array([5.56, 5.70, 5.91, 6.40, 6.80, 7.05, 8.90, 8.70, 9.00, 9.05])
    rt = CARTRegressor(max_depth=1).fit(xr, yr)
    s = rt.root_.thr
    c1, c2 = rt.root_.left.leaf, rt.root_.right.leaf
    print("书例5.2: 切分点 s=%.1f, c1=%.2f, c2=%.2f（书: s=6.5, c1=6.24, c2=8.91）"
          % (s, c1, c2))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(xr, yr, s=30, zorder=3, label="数据")
    ax.plot([xr[0, 0], s], [c1, c1], "tab:orange", lw=3, label="R1 输出 c1")
    ax.plot([s, xr[-1, 0]], [c2, c2], "tab:green", lw=3, label="R2 输出 c2")
    ax.axvline(s, color="gray", ls="--")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.set_title("CART 回归树（书例5.2，s=%.1f）" % s)
    fig.savefig("fig/tree_regression.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
