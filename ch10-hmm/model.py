# -*- coding: utf-8 -*-
"""第10章 隐马尔可夫模型（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第10章。
"""
import numpy as np


class HMM(object):
    """离散观测隐马尔可夫模型 λ=(A, B, π)（书10.1）。

    前向/后向（书10.3）、Viterbi（书10.5）、Baum-Welch 学习（书10.4），
    前向后向采用缩放，Viterbi 在对数域寻找最优状态路径。
    """

    def __init__(self, A, B, pi):
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.pi = np.array(pi, dtype=float)
        if self.A.ndim != 2 or not len(self.A) or self.A.shape != (len(self.A), len(self.A)):
            raise ValueError("A 必须为非空的状态转移概率方阵")
        self.N = self.A.shape[0]
        if self.B.ndim != 2 or self.B.shape[0] != self.N or not self.B.shape[1]:
            raise ValueError("B 必须为每个状态提供观测概率")
        if self.pi.shape != (self.N,):
            raise ValueError("pi 必须为每个状态提供初始概率")
        for probs in (self.A, self.B, self.pi):
            if (not np.isfinite(probs).all() or np.any(probs < 0)
                    or not np.allclose(probs.sum(axis=-1), 1.0)):
                raise ValueError("A、B 的每一行以及 pi 必须是概率分布")
        self.M = self.B.shape[1]

    def _observations(self, O):
        O = np.asarray(O)
        if (O.ndim != 1 or not O.size or not np.issubdtype(O.dtype, np.integer)
                or np.any(O < 0) or np.any(O >= self.M)):
            raise ValueError("观测序列必须由有效的观测下标组成，且不能为空")
        return O

    # ---------- 概率计算 ----------
    def forward(self, O):
        """前向算法（书算法10.1，缩放版）。返回 (P(O|λ), alpha_hat, c)。"""
        O = self._observations(O)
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
        c = np.asarray(c, dtype=float)
        return self._backward_scaled(self._observations(O), c) / c[:, None]

    def _backward_scaled(self, O, c):
        if c.shape != O.shape or not np.isfinite(c).all() or np.any(c <= 0):
            raise ValueError("缩放因子必须为正，观测概率为零时无法计算缩放后向量")
        T = len(O)
        beta = np.zeros((T, self.N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = np.dot(self.A, self.B[:, O[t + 1]] * beta[t + 1]) / c[t + 1]
        return beta

    def forward_raw(self, O):
        """未缩放前向概率 α（短序列数值稳定，用于与书中数值对照）。"""
        O = self._observations(O)
        T = len(O)
        alpha = np.zeros((T, self.N))
        alpha[0] = self.pi * self.B[:, O[0]]
        for t in range(1, T):
            alpha[t] = np.dot(alpha[t - 1], self.A) * self.B[:, O[t]]
        return alpha

    def backward_raw(self, O):
        """未缩放后向概率 β（用于与书中数值对照）。"""
        O = self._observations(O)
        T = len(O)
        beta = np.zeros((T, self.N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = np.dot(self.A, self.B[:, O[t + 1]] * beta[t + 1])
        return beta

    def viterbi(self, O):
        """维特比算法（书10.5 算法10.2）。返回 (最优状态路径, 最大概率)。"""
        O = self._observations(O)
        T = len(O)
        with np.errstate(divide="ignore"):
            log_A, log_B, log_pi = np.log(self.A), np.log(self.B), np.log(self.pi)
        delta = log_pi + log_B[:, O[0]]               # 书式10.39
        psi = np.zeros((T, self.N), dtype=int)
        for t in range(1, T):
            s = delta[:, None] + log_A                # 书式10.40 内部
            psi[t] = np.argmax(s, axis=0)
            delta = np.max(s, axis=0) + log_B[:, O[t]]
        P = float(np.exp(delta.max()))                # 书式10.41
        path = [int(np.argmax(delta))]
        for t in range(T - 1, 0, -1):
            path.append(int(psi[t, path[-1]]))          # 书式10.42 回溯
        return list(reversed(path)), P

    # ---------- 学习：Baum-Welch（书10.4） ----------
    def fit(self, O_list, n_iter=50, tol=1e-6):
        sequences = [self._observations(O) for O in O_list]
        if not sequences:
            raise ValueError("训练至少需要一条观测序列")
        self.loglik_history_ = []
        for _ in range(n_iter):
            acc_A = np.zeros_like(self.A)
            acc_B = np.zeros_like(self.B)
            acc_pi = np.zeros(self.N)
            total_ll = 0.0
            for O in sequences:
                _, alpha, c = self.forward(O)
                beta = self._backward_scaled(O, c)
                total_ll += np.log(c).sum()
                gamma = alpha * beta                     # 书式10.29/10.30 比例
                gamma /= gamma.sum(axis=1, keepdims=True)
                for t in range(len(O) - 1):
                    xi = alpha[t, :, None] * self.A \
                        * (self.B[:, O[t + 1]] * beta[t + 1])[None, :]  # 书式10.31
                    acc_A += xi / xi.sum()
                acc_pi += gamma[0]
                for k in range(self.M):
                    acc_B[:, k] += gamma[O == k].sum(axis=0)
            self.pi = acc_pi / len(sequences)          # 书式10.32-10.34（多序列平均）
            for counts, probs in ((acc_A, self.A), (acc_B, self.B)):
                totals = counts.sum(axis=1, keepdims=True)
                np.divide(counts, totals, out=probs, where=totals > 0)
            self.loglik_history_.append(float(total_ll))
            if len(self.loglik_history_) > 1 \
                    and abs(total_ll - self.loglik_history_[-2]) < tol:
                break
        return self

    def predict(self, O):
        """返回 Viterbi 最优状态路径（统一接口）。"""
        return self.viterbi(O)[0]


def sample_from(A, B, pi, T, rng):
    """按 (A,B,π) 采样一条观测序列（状态与观测下标）。"""
    N = len(pi)
    s = int(rng.choice(N, p=pi))
    obs = []
    for _ in range(T):
        obs.append(int(rng.choice(B.shape[1], p=B[s])))
        s = int(rng.choice(N, p=A[s]))
    return obs
