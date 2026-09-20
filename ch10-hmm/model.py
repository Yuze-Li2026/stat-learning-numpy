# -*- coding: utf-8 -*-
"""第10章 隐马尔可夫模型（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第10章。
"""
import numpy as np


class HMM(object):
    """离散观测隐马尔可夫模型 λ=(A, B, π)（书10.1）。

    前向/后向（书10.3）、Viterbi（书10.5）、Baum-Welch 学习（书10.4），
    全部采用缩放（归一化 α/β）避免概率下溢。
    """

    def __init__(self, A, B, pi):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.pi = np.asarray(pi, dtype=float)
        self.N = self.A.shape[0]
        self.M = self.B.shape[1]

    # ---------- 概率计算 ----------
    def forward(self, O):
        """前向算法（书算法10.1，缩放版）。返回 (P(O|λ), alpha_hat, c)。"""
        T = len(O)
        alpha = np.zeros((T, self.N))
        c = np.zeros(T)
        alpha[0] = self.pi * self.B[:, O[0]]            # 书式10.15
        c[0] = alpha[0].sum()
        if c[0] > 0:
            alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = np.dot(alpha[t - 1], self.A) * self.B[:, O[t]]  # 书式10.16
            c[t] = alpha[t].sum()
            if c[t] > 0:
                alpha[t] /= c[t]
        return float(np.prod(c)), alpha, c

    def backward(self, O, c):
        """后向算法（书式10.20-10.22，缩放版，需前向缩放因子 c）。"""
        T = len(O)
        beta = np.zeros((T, self.N))
        beta[-1] = 1.0 / c[-1]
        for t in range(T - 2, -1, -1):
            beta[t] = np.dot(self.A, self.B[:, O[t + 1]] * beta[t + 1]) / c[t]
        return beta

    def forward_raw(self, O):
        """未缩放前向概率 α（短序列数值稳定，用于与书中数值对照）。"""
        T = len(O)
        alpha = np.zeros((T, self.N))
        alpha[0] = self.pi * self.B[:, O[0]]
        for t in range(1, T):
            alpha[t] = np.dot(alpha[t - 1], self.A) * self.B[:, O[t]]
        return alpha

    def backward_raw(self, O):
        """未缩放后向概率 β（用于与书中数值对照）。"""
        T = len(O)
        beta = np.zeros((T, self.N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = np.dot(self.A, self.B[:, O[t + 1]] * beta[t + 1])
        return beta

    def viterbi(self, O):
        """维特比算法（书10.5 算法10.2）。返回 (最优状态路径, 最大概率)。"""
        T = len(O)
        delta = np.zeros((T, self.N))
        psi = np.zeros((T, self.N), dtype=int)
        delta[0] = self.pi * self.B[:, O[0]]            # 书式10.39
        for t in range(1, T):
            s = delta[t - 1, :, None] * self.A          # 书式10.40 内部
            psi[t] = np.argmax(s, axis=0)
            delta[t] = np.max(s, axis=0) * self.B[:, O[t]]
        P = float(delta[-1].max())                      # 书式10.41
        path = [int(np.argmax(delta[-1]))]
        for t in range(T - 1, 0, -1):
            path.append(int(psi[t, path[-1]]))          # 书式10.42 回溯
        return list(reversed(path)), P

    # ---------- 学习：Baum-Welch（书10.4） ----------
    def fit(self, O_list, n_iter=50, tol=1e-6):
        rng = np.random.RandomState(42)
        self.loglik_history_ = []
        for _ in range(n_iter):
            acc_A = np.zeros_like(self.A)
            acc_B = np.zeros_like(self.B)
            acc_pi = np.zeros(self.N)
            total_ll = 0.0
            for O in O_list:
                O = np.asarray(O, dtype=int)
                T = len(O)
                P, alpha, c = self.forward(O)
                beta = self.backward(O, c)
                total_ll += np.log(P + 1e-300)
                gamma = alpha * beta                     # 书式10.29/10.30 比例
                gamma /= gamma.sum(axis=1, keepdims=True)
                xi = np.zeros((T - 1, self.N, self.N))
                for t in range(T - 1):
                    xi[t] = alpha[t, :, None] * self.A \
                        * (self.B[:, O[t + 1]] * beta[t + 1])[None, :]  # 书式10.31
                    xi[t] /= xi[t].sum()
                acc_pi += gamma[0]
                acc_A += xi.sum(axis=0)
                for k in range(self.M):
                    acc_B[:, k] += gamma[O == k].sum(axis=0)
            self.pi = acc_pi / len(O_list)              # 书式10.32-10.34（多序列平均）
            self.A = acc_A / acc_A.sum(axis=1, keepdims=True)
            self.B = acc_B / acc_B.sum(axis=1, keepdims=True)
            self.loglik_history_.append(float(total_ll))
            if len(self.loglik_history_) > 1 \
                    and abs(total_ll - self.loglik_history_[-2]) < tol:
                break
        return self

    def predict(self, O):
        """返回 Viterbi 最优状态路径（统一接口）。"""
        return self.viterbi(np.asarray(O, dtype=int))[0]


def sample_from(A, B, pi, T, rng):
    """按 (A,B,π) 采样一条观测序列（状态与观测下标）。"""
    N = len(pi)
    s = int(rng.choice(N, p=pi))
    obs = []
    for _ in range(T):
        obs.append(int(rng.choice(B.shape[1], p=B[s])))
        s = int(rng.choice(N, p=A[s]))
    return obs
