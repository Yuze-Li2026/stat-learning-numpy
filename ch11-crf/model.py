# -*- coding: utf-8 -*-
"""第11章 条件随机场（纯 NumPy 实现）：线性链 CRF。

参考：《统计学习方法》(第2版) 第11章。
"""
import numpy as np


def _logsumexp(z, axis=None, keepdims=False):
    m = np.max(z, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))
    if not keepdims and axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


class LinearChainCRF(object):
    """线性链条件随机场（书11.2）。

    参数化形式（书式11.10/11.22）：
        P(y|x) = exp(w·F(y,x)) / Z_w(x)
    标签以 0..L-1 编码，另设特殊状态 start=L 与 stop=L+1。

    - 概率计算：前向-后向算法（书11.3），得 Z(x) 与边缘概率 P(y_{i-1}=a,y_i=b|x)；
    - 学习：极大化对数似然（书式11.32），L-BFGS（书11.4.2，自实现 two-loop recursion）；
    - 预测：维特比（书11.5 算法11.3）。
    特征函数签名：f(prev, cur, x, i) -> float，位置 i 从 1 起，prev 可为 start(L)。
    """

    def __init__(self, tol=1e-6, max_iter=300, memory=10):
        self.tol = tol
        self.max_iter = max_iter
        self.memory = memory

    # ---------- 特征张量 ----------
    def _make_Fs(self, X_list, y_list, features):
        if getattr(self, "n_labels_", None) is None:
            self.n_labels_ = int(max(max(y) for y in y_list)) + 1
        L = self.n_labels_
        Fs, Ys = [], []
        for x, y in zip(X_list, y_list):
            T = len(y)
            F = np.zeros((T, L + 1, L, len(features)))
            for i in range(T):
                for a in range(L + 1):            # a == L 表示 start
                    for b in range(L):
                        for k, f in enumerate(features):
                            F[i, a, b, k] = f(a, b, x, i + 1)
            Fs.append(F)
            Ys.append(np.asarray(y, dtype=int))
        self.Fs_ = Fs
        self.Ys_ = Ys
        return Fs, Ys

    # ---------- 前向-后向（书11.3） ----------
    def _forward_backward(self, F, w):
        T, A, B, _ = F.shape
        S = np.einsum("iabk,k->iab", F, w)              # 局部得分矩阵
        log_alpha = np.full((T, B), -np.inf)
        log_alpha[0] = S[0, A - 1]                      # 书式11.28 初值（start 行）
        for i in range(1, T):
            log_alpha[i] = _logsumexp(log_alpha[i - 1, :, None] + S[i, :B], axis=0)
        logZ = float(_logsumexp(log_alpha[T - 1]))
        log_beta = np.full((T, B), -np.inf)
        log_beta[T - 1] = 0.0
        for i in range(T - 2, -1, -1):
            log_beta[i] = _logsumexp(S[i + 1, :B] + log_beta[i + 1][None, :], axis=1)
        marg = []                                       # 边缘 P(y_{i-1}=a, y_i=b|x)
        for i in range(T):
            if i == 0:
                logp = S[0, A - 1] + log_beta[0]
            else:
                logp = log_alpha[i - 1, :, None] + S[i, :B] + log_beta[i][None, :]
            marg.append(np.exp(logp - logZ))
        return logZ, S, marg

    def _loglik(self, Fs, Ys, w):
        total = 0.0
        grads = []
        for F, y in zip(Fs, Ys):
            T, A, B, K = F.shape
            logZ, S, marg = self._forward_backward(F, w)
            total += float(sum(S[i, (A - 1) if i == 0 else y[i - 1], y[i]]
                               for i in range(T))) - logZ
            G = np.zeros(K)                             # 梯度（书式11.33/11.34）
            for i in range(T):
                a_prev = (A - 1) if i == 0 else y[i - 1]
                G += F[i, a_prev, y[i]]
                if i == 0:
                    G -= np.einsum("b,bk->k", marg[i], F[i, A - 1, :, :])
                else:
                    G -= np.einsum("ab,abk->k", marg[i], F[i, :B])
            grads.append(G)
        return float(total), np.sum(grads, axis=0)

    # ---------- L-BFGS（书11.4.2） ----------
    def _two_loop(self, g, s_list, y_list):
        pairs = [(s, y) for s, y in zip(s_list, y_list)
                 if float(np.dot(y, s)) > 1e-12]
        q = g.copy()
        alphas = []
        for s, y in reversed(pairs):
            rho = 1.0 / float(np.dot(y, s))
            alpha = rho * float(np.dot(s, q))
            alphas.append(alpha)
            q = q - alpha * y
        if pairs:
            gamma = float(np.dot(pairs[-1][0], pairs[-1][1])) / float(
                np.dot(pairs[-1][1], pairs[-1][1]))
        else:
            gamma = 1.0
        r = gamma * q
        for (s, y), alpha in zip(pairs, reversed(alphas)):
            rho = 1.0 / float(np.dot(y, s))
            beta = rho * float(np.dot(y, r))
            r = r + s * (alpha - beta)
        return r

    def _lbfgs(self, Fs, Ys, n_feat):
        w = np.zeros(n_feat)
        s_list, y_list = [], []
        ll_hist = []
        for _ in range(self.max_iter):
            ll, g = self._loglik(Fs, Ys, w)
            ll_hist.append(ll)
            if np.max(np.abs(g)) < self.tol:
                break
            d = self._two_loop(g, s_list, y_list)
            if (not np.all(np.isfinite(d))) or float(np.dot(g, d)) <= 0:
                d = g.copy()                           # 方向保护：退回梯度上升
                s_list, y_list = [], []
            step = 1.0
            ok = False
            while step > 1e-16:
                wn = w + step * d
                lln, _ = self._loglik(Fs, Ys, wn)
                if lln >= ll + 1e-4 * step * float(np.dot(g, d)):
                    ok = True
                    break
                step *= 0.5
            if not ok:
                s_list, y_list = [], []
                continue
            wn = w + step * d
            _, gn = self._loglik(Fs, Ys, wn)
            s_list.append(wn - w)
            y_list.append(gn - g)
            if len(s_list) > self.memory:
                s_list.pop(0)
                y_list.pop(0)
            w = wn
        self.loglik_history_ = ll_hist
        return w

    # ---------- 学习与预测 ----------
    def fit(self, X_list, y_list, features):
        """学习参数 w（拟牛顿法）。X_list/y_list：序列列表。"""
        rng = np.random.RandomState(42)      # 接口约定：固定随机种子
        self.features_ = features
        Fs, Ys = self._make_Fs(X_list, y_list, features)
        self.w_ = self._lbfgs(Fs, Ys, len(features))
        return self

    def log_prob(self, x, y, features=None):
        """log P(y|x)（书式11.10）。"""
        Fs, Ys = self._make_Fs([x], [np.asarray(y, dtype=int)],
                               features or self.features_)
        ll, _ = self._loglik(Fs, Ys, self.w_)
        return float(ll)

    def logZ(self, x, features=None):
        """log Z(x)（配分函数对数）。"""
        Fs, _ = self._make_Fs([x], [np.zeros(len(x), dtype=int)],
                              features or self.features_)
        logZ, _, _ = self._forward_backward(Fs[0], self.w_)
        return float(logZ)

    def _viterbi(self, F, w):
        T, A, B, _ = F.shape
        S = np.einsum("iabk,k->iab", F, w)
        delta = np.full((T, B), -np.inf)
        psi = np.zeros((T, B), dtype=int)
        delta[0] = S[0, A - 1]                          # 书式11.40
        for i in range(1, T):
            v = delta[i - 1, :, None] + S[i, :B]        # 书式11.41 内部
            psi[i] = np.argmax(v, axis=0)
            delta[i] = np.max(v, axis=0)
        path = [int(np.argmax(delta[T - 1]))]
        for i in range(T - 1, 0, -1):                   # 书式11.42 回溯
            path.append(int(psi[i, path[-1]]))
        return list(reversed(path))

    def predict(self, X_list):
        """维特比最优标注序列（书算法11.3）。"""
        out = []
        for x in X_list:
            Fs, _ = self._make_Fs([x], [np.zeros(len(x), dtype=int)], self.features_)
            out.append(self._viterbi(Fs[0], self.w_))
        return out
