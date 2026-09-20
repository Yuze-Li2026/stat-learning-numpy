# -*- coding: utf-8 -*-
"""第6章 逻辑斯谛回归与最大熵模型 demo：Iris 二分类/多分类 + 书例6.2。"""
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

from common.datasets import load_iris                 # noqa: E402
from model import LogisticRegression, MaxEnt          # noqa: E402


def make_grid(lo=-3.2, hi=3.2, n=140):
    x0 = np.linspace(lo, hi, n)
    x1 = np.linspace(lo, hi, n)
    g0, g1 = np.meshgrid(x0, x1)
    return g0, g1, np.c_[g0.ravel(), g1.ravel()]


def main():
    os.makedirs("fig", exist_ok=True)
    X, y, names = load_iris()

    # ---- 二分类：versicolor(0) vs virginica(1)，前两特征，标准化 ----
    mask = y != 0
    Xb = X[mask, :2]
    yb = np.where(y[mask] == 1, 0, 1)
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(Xb))
    Xtr, ytr = Xb[idx[:70]], yb[idx[:70]]
    Xte, yte = Xb[idx[70:]], yb[idx[70:]]
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    Xtr_s = (Xtr - mu) / sd
    Xte_s = (Xte - mu) / sd

    lr_newton = LogisticRegression(solver="newton").fit(Xtr_s, ytr)
    lr_gd = LogisticRegression(solver="gd", eta=1.0, max_iter=5000).fit(Xtr_s, ytr)
    acc_n = float(np.mean(lr_newton.predict(Xte_s) == yte))
    acc_g = float(np.mean(lr_gd.predict(Xte_s) == yte))
    print("二项逻辑斯谛回归 牛顿法测试准确率=%.3f | 梯度下降=%.3f" % (acc_n, acc_g))

    # ---- 决策边界 + 概率等高线（牛顿法）----
    g0, g1, G = make_grid()
    P = lr_newton.predict_proba(G)[:, 1].reshape(g0.shape)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    cs = ax.contourf(g0, g1, P, levels=np.linspace(0.0, 1.0, 21), cmap="coolwarm",
                     alpha=0.75)
    ax.contour(g0, g1, P, levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(Xtr_s[ytr == 0, 0], Xtr_s[ytr == 0, 1], c="tab:red", marker="o",
               s=16, label="versicolor")
    ax.scatter(Xtr_s[ytr == 1, 0], Xtr_s[ytr == 1, 1], c="tab:blue", marker="x",
               s=22, label="virginica")
    fig.colorbar(cs, label="P(Y=1|x)")
    ax.set_title("二项逻辑斯谛回归（牛顿法），acc=%.3f" % acc_n)
    ax.legend(fontsize=8)
    fig.savefig("fig/logreg_boundary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 收敛曲线：牛顿法 vs 梯度下降 ----
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lr_newton.loglik_history_, "-o", ms=3, label="牛顿法")
    ax.plot(lr_gd.loglik_history_, "-", label="梯度下降")
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("对数似然")
    ax.legend()
    ax.set_title("对数似然收敛对比（牛顿法远快于梯度下降）")
    fig.savefig("fig/logreg_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 多项逻辑斯谛回归（softmax）----
    Xa, ya = X[:, :2], y
    ida = rng.permutation(len(Xa))
    Xtr_a, ytr_a = Xa[ida[:100]], ya[ida[:100]]
    Xte_a, yte_a = Xa[ida[100:]], ya[ida[100:]]
    mu_a, sd_a = Xtr_a.mean(axis=0), Xtr_a.std(axis=0)
    Xtr_a = (Xtr_a - mu_a) / sd_a
    Xte_a = (Xte_a - mu_a) / sd_a
    lr_multi = LogisticRegression(solver="gd", eta=0.5, max_iter=5000, multi=True) \
        .fit(Xtr_a, ytr_a)
    acc_m = float(np.mean(lr_multi.predict(Xte_a) == yte_a))
    print("多项逻辑斯谛回归（softmax）测试准确率=%.3f" % acc_m)
    g0, g1, G = make_grid()
    Z = lr_multi.predict(G).reshape(g0.shape)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.contourf(g0, g1, Z, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=["#ffcccc", "#ccffcc", "#ccccff"], alpha=0.6)
    for c, lab in zip((0, 1, 2), names):
        ax.scatter(Xtr_a[ytr_a == c, 0], Xtr_a[ytr_a == c, 1], s=12, label=lab)
    ax.legend(fontsize=8)
    ax.set_title("多项逻辑斯谛回归决策区域（acc=%.3f）" % acc_m)
    fig.savefig("fig/logreg_softmax_iris.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 最大熵模型（拟牛顿法，书6.3.2）vs 逻辑斯谛回归 ----
    me = MaxEnt(solver="bfgs", max_iter=300).fit(Xtr_s, ytr)
    acc_me = float(np.mean(me.predict(Xte_s) == yte))
    print("最大熵模型（L-BFGS）测试准确率=%.3f（牛顿法逻辑斯谛回归=%.3f）"
          % (acc_me, acc_n))
    g0, g1, G = make_grid()
    Zme = me.predict(G).reshape(g0.shape)
    Zlr = lr_newton.predict(G).reshape(g0.shape)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, Zp, tt in zip(axes, (Zlr, Zme),
                          ("逻辑斯谛回归（牛顿法）", "最大熵模型（L-BFGS）")):
        ax.contourf(g0, g1, Zp, levels=[-0.5, 0.5, 1.5], colors=["#ffcccc", "#ccccff"],
                    alpha=0.6)
        ax.scatter(Xtr_s[ytr == 0, 0], Xtr_s[ytr == 0, 1], c="tab:red", s=10)
        ax.scatter(Xtr_s[ytr == 1, 0], Xtr_s[ytr == 1, 1], c="tab:blue", s=10)
        ax.set_title(tt)
    fig.savefig("fig/maxent_iris.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 最大熵模型 IIS 学习（书6.3.1 算法6.1）：0/1 指示特征，书表5.1 贷款数据 ----
    Xl = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 1], [0, 1, 1, 0],
                   [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1],
                   [1, 0, 1, 2], [1, 0, 1, 2], [2, 0, 1, 2], [2, 0, 1, 1],
                   [2, 1, 0, 1], [2, 1, 0, 2], [2, 0, 0, 0]])
    yl = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0])
    feats = []
    for c in (0, 1):
        for j in range(4):
            for v in np.unique(Xl[:, j]):
                feats.append(lambda x, yy, c=c, j=j, v=v: float(
                    int(x[j] == v) and int(yy == c)))     # f(x,y)=I(x_j=v, y=c)
    me_iis = MaxEnt(solver="iis", max_iter=300).fit(Xl, yl, features=feats)
    acc_iis = float(np.mean(me_iis.predict(Xl) == yl))
    print("最大熵模型（IIS，书表5.1 数据）训练准确率=%.3f" % acc_iis)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(me_iis.loglik_history_)
    ax.set_xlabel("IIS 迭代次数")
    ax.set_ylabel("对数似然")
    ax.set_title("IIS 学习对数似然收敛（书算法6.1）")
    fig.savefig("fig/maxent_iis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 《统计学习方法》例6.2：约束 P(A)+P(B)=3/10 的最大熵分布（解析解）----
    # 模型 P(x) = exp(w·f(x))/Z，f(x)=I(x∈{A,B})。由 2e^w/(2e^w+3)=0.3 解得 e^w=9/14。
    t = 9.0 / 14.0
    P_ex = np.array([t, t, 1.0, 1.0, 1.0]) / (2.0 * t + 3.0)
    print("书例6.2: P(A..E) =", np.round(P_ex, 4),
          "（书: 3/20, 3/20, 7/30, 7/30, 7/30 = 0.15, 0.15, 0.2333, 0.2333, 0.2333）")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["A", "B", "C", "D", "E"], P_ex, color="tab:green", alpha=0.7, label="最大熵分布")
    ax.axhline(1.0 / 5.0, color="gray", ls="--", label="均匀分布")
    ax.set_ylabel("P(X)")
    ax.legend()
    ax.set_title("书例6.2：约束 P(A)+P(B)=0.3 下的最大熵分布")
    fig.savefig("fig/maxent_book.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
