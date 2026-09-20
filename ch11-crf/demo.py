# -*- coding: utf-8 -*-
"""第11章 条件随机场 demo：书例11.1 复现 + 小型序列标注学习。"""
import itertools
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

from model import LinearChainCRF   # noqa: E402


def book_features():
    """《统计学习方法》例11.1 的特征（书11.2.2）：标签 y∈{1,2} 编码为 0/1。

    转移特征 t1..t5 与状态特征 s1..s4，位置 i 从 1 起，prev 可为 start(L)。
    """
    feats = []
    # 转移特征（λ）
    feats.append(lambda a, b, x, i: 1.0 if (a == 0 and b == 1 and i in (2, 3)) else 0.0)  # t1 λ=1
    feats.append(lambda a, b, x, i: 1.0 if (a == 0 and b == 0 and i == 2) else 0.0)      # t2 λ=0.5
    feats.append(lambda a, b, x, i: 1.0 if (a == 1 and b == 0 and i == 3) else 0.0)      # t3 λ=1
    feats.append(lambda a, b, x, i: 1.0 if (a == 1 and b == 0 and i == 2) else 0.0)      # t4 λ=1
    feats.append(lambda a, b, x, i: 1.0 if (a == 1 and b == 1 and i == 3) else 0.0)      # t5 λ=0.2
    # 状态特征（μ）
    feats.append(lambda a, b, x, i: 1.0 if (b == 0 and i == 1) else 0.0)                 # s1 μ=1
    feats.append(lambda a, b, x, i: 1.0 if (b == 0 and i in (1, 2)) else 0.0)            # s2 μ=0.5
    feats.append(lambda a, b, x, i: 1.0 if (b == 0 and i in (2, 3)) else 0.0)            # s3 μ=0.8
    feats.append(lambda a, b, x, i: 1.0 if (b == 1 and i == 3) else 0.0)                 # s4 μ=0.5
    return feats


W_BOOK = np.array([1.0, 0.5, 1.0, 1.0, 0.2, 1.0, 0.5, 0.8, 0.5])


def book_matrices():
    """书式11.18-11.21 势矩阵 M1(x)~M3(x) 的对数势。"""
    m1 = np.array([[1.5, 0.0], [-np.inf, -np.inf]])     # a01=e^1.5, a02=e^0
    m2 = np.array([[1.8, 1.0], [2.3, 0.0]])             # b11..b22
    m3 = np.array([[0.8, 1.5], [1.8, 0.7]])             # c11..c22（c12=t1+s4）
    return [m1, m2, m3]


def make_template_features():
    """学习用特征模板：4 个转移特征 I(y_{i-1}=a, y_i=b) + 6 个状态特征 I(y_i=c)·x_i[j]。"""
    feats = []
    for a in range(2):
        for b in range(2):
            def _t(aa, bb):
                return lambda p, c, x, i: 1.0 if (p == aa and c == bb) else 0.0
            feats.append(_t(a, b))
    for c in range(2):
        for j in range(3):
            def _s(cc, jj):
                return lambda p, c, x, i: float(x[i - 1][jj] * (c == cc))
            feats.append(_s(c, j))
    return feats


def main():
    os.makedirs("fig", exist_ok=True)

    # ---- 书例11.1：概率计算（书11.2.2/11.3） ----
    feats = book_features()
    x = [np.zeros(1)] * 3                    # 观测占位（例11.1 特征与 x 无关）
    crf = LinearChainCRF()
    crf._make_Fs([x], [np.array([0, 1, 0])], feats)   # 用含标签1的占位确定 L=2
    crf.w_ = W_BOOK
    logZ = crf.logZ(x, features=feats)
    z_ref = (np.exp(4.1) + np.exp(4.8) + np.exp(4.3) + np.exp(3.2) + np.exp(3.1)
             + np.exp(3.8) + np.exp(1.8) + np.exp(0.7))
    print("书例11.1: Z(x) = %.2f（矩阵乘积 e^4.1+e^4.8+...+e^0.7 = %.2f）"
          % (np.exp(logZ), z_ref))

    labels = ["(1,1,1)", "(1,1,2)", "(1,2,1)", "(1,2,2)", "(2,1,1)", "(2,1,2)",
              "(2,2,1)", "(2,2,2)"]
    probs = []
    for y in itertools.product((0, 1), repeat=3):
        probs.append(np.exp(crf.log_prob(x, list(y), features=feats)))
    probs = np.array(probs)
    for lab, p in zip(labels, probs):
        print("  P(y=%s|x) = %.4f" % (lab, p))
    print("  分布和 = %.6f（应为 1）；最可能路径 y=(1,1,2)，P=%.4f"
          % (probs.sum(), probs.max()))

    mats = book_matrices()
    fig = plt.figure(figsize=(12, 4.5))
    for idx, (M, tt) in enumerate(zip(mats, ["M1(x)", "M2(x)", "M3(x)"])):
        ax = fig.add_axes([0.02 + idx * 0.17, 0.18, 0.15, 0.6])
        mm = np.ma.masked_invalid(M)
        im = ax.imshow(mm, cmap="YlGnBu", vmin=0, vmax=2.5)
        for r in range(2):
            for c in range(2):
                txt = "%.1f" % M[r, c] if np.isfinite(M[r, c]) else "0"
                color = "black" if np.isfinite(M[r, c]) else "gray"
                ax.text(c, r, txt, ha="center", va="center", fontsize=9, color=color)
        ax.set_title("%s（对数势）" % tt, fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["y=1", "y=2"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["y_{i-1}=1", "y_{i-1}=2"])
    ax1 = fig.add_axes([0.55, 0.18, 0.42, 0.6])
    bars = ax1.bar(labels, probs, color="tab:cyan")
    for b, p in zip(bars, probs):
        ax1.text(b.get_x() + b.get_width() / 2, p, "%.3f" % p, ha="center",
                 va="bottom", fontsize=7)
    ax1.set_ylabel("P(y|x)")
    ax1.set_title("书例11.1：全部 8 条状态路径的条件概率")
    plt.setp(ax1.get_xticklabels(), rotation=45, fontsize=7)
    fig.savefig("fig/crf_book_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 小型序列标注：CRF 学习（拟牛顿法）+ Viterbi 预测 ----
    rng = np.random.RandomState(42)
    n_seq, T = 8, 15

    def gen_seq():
        xs = rng.rand(T, 3)
        y = []
        for i in range(T):
            base = 1 if xs[i, 0] > 0.5 else 0
            if i > 0 and xs[i, 1] < 0.45:       # 45% 位置沿用前一标签（转移依赖）
                base = y[-1]
            y.append(base)
        return xs, np.array(y)

    X_list, y_list = zip(*[gen_seq() for _ in range(n_seq)])
    X_list, y_list = list(X_list), list(y_list)

    feats_l = make_template_features()
    crf2 = LinearChainCRF(max_iter=300).fit(X_list[:6], y_list[:6], feats_l)
    print("CRF 学习：训练对数似然 %.3f -> %.3f" % (crf2.loglik_history_[0],
                                                  crf2.loglik_history_[-1]))
    preds = crf2.predict(X_list[6:])
    acc = float(np.mean([np.mean(p == y) for p, y in zip(preds, y_list[6:])]))
    print("CRF 测试序列标注准确率=%.3f" % acc)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(crf2.loglik_history_)
    ax.set_xlabel("L-BFGS 迭代次数")
    ax.set_ylabel("训练对数似然")
    ax.set_title("CRF 学习（拟牛顿法）：对数似然收敛，测试 acc=%.3f" % acc)
    fig.savefig("fig/crf_training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
