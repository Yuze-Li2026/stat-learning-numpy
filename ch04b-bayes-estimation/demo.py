# -*- coding: utf-8 -*-
"""第4章 贝叶斯估计 demo：《统计学习方法》例4.2 复现 + 平滑参数对比。"""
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

from model import BayesNaiveBayes   # noqa: E402


def book_table_4_2():
    """《统计学习方法》表4.2（例4.2，与表4.1 同数据）训练数据。X2: S=0, M=1, L=2。"""
    x1 = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    x2 = [0, 1, 1, 0, 0, 0, 1, 1, 2, 2, 2, 1, 1, 2, 2]
    y = [-1, -1, 1, 1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, -1]
    return np.c_[x1, x2], np.array(y)


def main():
    os.makedirs("fig", exist_ok=True)
    X, y = book_table_4_2()

    # ---- 例4.2：λ=1 的贝叶斯估计复现 ----
    x = np.array([[2, 0]])                       # x = (2, S)^T
    nb1 = BayesNaiveBayes(lam=1.0).fit(X, y)
    nb0 = BayesNaiveBayes(lam=0.0).fit(X, y)
    lp1 = nb1._log_proba(x)[0]
    lp0 = nb0._log_proba(x)[0]
    # 书例4.2：P(Y=+1)P(X|Y=+1) = 10/17·4/12·2/12 = 80/2448
    #         P(Y=-1)P(X|Y=-1) = 7/17·3/9·4/9 = 84/1377
    # 类别顺序 classes_ = [-1, +1]，故 logp[0]=Y=-1，logp[1]=Y=+1
    print("例4.2 (lam=1): P(Y=-1)P(X|Y=-1)=%.6f (=84/1377=%.6f), "
          "P(Y=+1)P(X|Y=+1)=%.6f (=80/2448=%.6f)"
          % (np.exp(lp1[0]), 84.0 / 1377.0, np.exp(lp1[1]), 80.0 / 2448.0))
    print("例4.2 (lam=0): P(Y=-1)P(X|Y=-1)=%.6f (=1/15=%.6f), "
          "P(Y=+1)P(X|Y=+1)=%.6f (=1/45=%.6f)"
          % (np.exp(lp0[0]), 1.0 / 15.0, np.exp(lp0[1]), 1.0 / 45.0))
    print("例4.2: lam=1 预测 y =", nb1.predict(x)[0],
          "| lam=0 预测 y =", nb0.predict(x)[0], "（书中：均为 y=-1）")

    # ---- 不同 λ 下的条件概率估计对比 ----
    lams = [0.0, 0.5, 1.0, 2.0]
    keys = [(1, 0, 2), (0, 0, 2), (1, 1, 0), (0, 1, 0)]   # (类别, 特征, 取值)
    key_labels = ["P(X1=2|Y=+1)", "P(X1=2|Y=-1)", "P(X2=S|Y=+1)", "P(X2=S|Y=-1)"]
    model_conds = []
    for lam in lams:
        m = BayesNaiveBayes(lam=lam).fit(X, y)
        model_conds.append([m.cond_[k] for k in keys])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    xpos = np.arange(len(keys))
    width = 0.18
    for i, lam in enumerate(lams):
        bars = ax.bar(xpos + (i - 1.5) * width, model_conds[i],
                      width, label="lambda=%.1f" % lam)
        for b, v in zip(bars, model_conds[i]):
            ax.text(b.get_x() + b.get_width() / 2, v, "%.3f" % v,
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xpos)
    ax.set_xticklabels(key_labels)
    ax.set_ylabel("条件概率估计")
    ax.set_title("贝叶斯估计：不同 λ 的条件概率（书式4.10）")
    ax.legend()
    fig.savefig("fig/bayes_estimation_lambda.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- λ=0 vs λ=1 后验概率对比 ----
    fig, ax = plt.subplots(figsize=(5, 4))
    for offset, (nb, lam, color) in enumerate(zip((nb0, nb1), (0, 1),
                                                  ("tab:gray", "tab:green"))):
        p = nb.predict_proba(x)[0]
        bars = ax.bar(np.arange(2) + offset * 0.35, p, 0.3,
                      label="lambda=%d" % lam, color=color)
        for b, v in zip(bars, p):
            ax.text(b.get_x() + b.get_width() / 2, v, "%.4f" % v,
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks([0.175, 1.175])
    ax.set_xticklabels(["Y=-1", "Y=+1"])
    ax.set_ylabel("后验概率 P(Y|X=(2,S))")
    ax.set_title("例4.2：λ=0 与 λ=1 的后验概率对比")
    ax.legend()
    fig.savefig("fig/bayes_estimation_book.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
