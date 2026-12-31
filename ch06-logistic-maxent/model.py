# -*- coding: utf-8 -*-
"""第6章 逻辑斯谛回归与最大熵模型（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第6章。
"""
import numpy as np


def _sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegression(object):
    """逻辑斯谛回归（书6.1）。

    - 二项模型（书式6.5/6.6）：solver='gd'（梯度下降）或 'newton'（牛顿法，书6.1.3）；
    - 多项模型（softmax，书6.1.4）：solver='gd'。
    目标为对数似然（书式6.7/6.8）；记录 loglik_history_。特征建议先标准化。
    """

    def __init__(self, solver="newton", eta=0.1, max_iter=500, tol=1e-8, multi=False):
        assert solver in ("gd", "newton")
        self.solver = solver
        self.eta = eta
        self.max_iter = max_iter
        self.tol = tol
        self.multi = multi

    def fit(self, X, y):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        X1 = np.c_[np.ones(len(X)), X]         # 偏置
        self.classes_ = np.unique(y)
        self.loglik_history_ = []
        if self.multi:
            self._fit_multi(X1, y)
        else:
            yy = (y == self.classes_[1]).astype(float)
            w = np.zeros(X1.shape[1])
            for _ in range(self.max_iter):
                p = _sigmoid(np.dot(X1, w))
                g = np.dot(X1.T, p - yy) / len(y)
                if self.solver == "newton":
                    S = np.maximum(p * (1.0 - p), 1e-12)
                    H = np.dot(X1.T * S, X1) / len(y)          # 书6.1.3 海森矩阵
                    w = w - np.linalg.solve(H + 1e-10 * np.eye(len(w)), g)
                else:
                    w = w - self.eta * g
                ll = float(np.mean(yy * np.log(p + 1e-300)
                                   + (1.0 - yy) * np.log(1.0 - p + 1e-300)))
                self.loglik_history_.append(ll)
                if len(self.loglik_history_) > 1 \
                        and abs(ll - self.loglik_history_[-2]) < self.tol:
                    break
            self.w_ = w
        return self

    def _fit_multi(self, X, y):
        K = len(self.classes_)
        Y = np.zeros((len(y), K))
        for k in range(K):
            Y[:, k] = (y == self.classes_[k]).astype(float)
        W = np.zeros((X.shape[1], K))
        for _ in range(self.max_iter):
            z = np.dot(X, W)
            z = z - z.max(axis=1, keepdims=True)
            P = np.exp(z)
            P = P / P.sum(axis=1, keepdims=True)
            W = W - self.eta * np.dot(X.T, P - Y) / len(y)     # softmax 梯度
            ll = float(np.mean(np.sum(Y * np.log(P + 1e-300), axis=1)))
            self.loglik_history_.append(ll)
            if len(self.loglik_history_) > 1 \
                    and abs(ll - self.loglik_history_[-2]) < self.tol:
                break
        self.W_ = W

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        X1 = np.c_[np.ones(len(X)), X]
        if self.multi:
            z = np.dot(X1, self.W_)
            z = z - z.max(axis=1, keepdims=True)
            P = np.exp(z)
            return P / P.sum(axis=1, keepdims=True)
        p = _sigmoid(np.dot(X1, self.w_))
        return np.c_[1.0 - p, p]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MaxEnt(object):
    """最大熵模型（书6.2）。

    模型（书式6.22/6.23）：P(y|x) = exp(Σ_i w_i f_i(x,y)) / Z(x)。
    梯度（书式6.32）：∂L/∂w_i = E_P̃[f_i] - E_P[f_i]。

    学习算法（书6.3）：
    - solver='bfgs'：拟牛顿法（L-BFGS，自实现 two-loop recursion，书6.3.2），
      适用于实值特征（默认特征模板 f(x,y)=x_j·I(y=c)，与逻辑斯谛回归等价）；
    - solver='iis'：改进迭代尺度算法（书6.3.1 算法6.1），要求特征非负
      （如 0/1 指示特征），对每个特征二分求解书式6.34 再按式6.35 更新。
    """

    def __init__(self, solver="bfgs", tol=1e-8, max_iter=300, memory=10):
        if solver not in ("bfgs", "iis"):
            raise ValueError("unknown MaxEnt solver")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
            raise ValueError("max_iter must be a nonnegative integer")
        if not isinstance(memory, (int, np.integer)) or memory < 1:
            raise ValueError("memory must be a positive integer")
        self.solver = solver
        self.tol = tol
        self.max_iter = max_iter
        self.memory = memory

    def fit(self, X, y, features=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or min(X.shape) == 0 or not np.all(np.isfinite(X)):
            raise ValueError("X must be a nonempty finite 2D array")
        if y.shape != (len(X),):
            raise ValueError("y must contain one label per input")
        if np.issubdtype(y.dtype, np.number) and not np.all(np.isfinite(y)):
            raise ValueError("numeric labels must be finite")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("MaxEnt requires at least two observed classes")
        self.n_features_in_ = X.shape[1]
        n = len(X)
        if features is None:
            # 默认特征模板：f(x,y) = x_j · I(y=c)，含偏置（j=0 时取 1.0）
            features = []
            for c in self.classes_:
                for j in range(X.shape[1] + 1):
                    features.append(lambda x, yy, c=c, j=j: float(
                        (1.0 if j == 0 else x[j - 1]) * (yy == c)))
        self.features_ = list(features)
        if not self.features_ or not all(callable(f) for f in self.features_):
            raise ValueError("features must be a nonempty list of callables")
        features = self.features_
        m = len(features)
        F = np.zeros((m, n, len(self.classes_)))
        for i, f in enumerate(features):
            for t in range(n):
                for k, c in enumerate(self.classes_):
                    F[i, t, k] = f(X[t], c)
        if not np.all(np.isfinite(F)):
            raise ValueError("feature functions must return finite values")
        if self.solver == "iis" and np.any(F < 0):
            raise ValueError("IIS requires nonnegative features")
        self.F_ = F
        kt = np.searchsorted(self.classes_, y)
        # 经验期望 E_P̃[f_i]（书式6.32 第一项）
        E = F[np.arange(m)[:, None], np.arange(n)[None, :], kt[None, :]].mean(axis=1)
        self.loglik_history_ = []
        if self.solver == "bfgs":
            self.w_ = self._bfgs(F, kt, E, n)
        else:
            self.w_ = self._iis(F, kt, E, n)
        return self

    # ---------- 公共计算 ----------
    def _logP_w(self, w, F):
        with np.errstate(over="raise", invalid="raise"):
            z = np.einsum("i,itk->tk", w, F)
            z = z - z.max(axis=1, keepdims=True)
            return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def _P_w(self, w, F):
        return np.exp(self._logP_w(w, F))

    def _loglik(self, P, kt, n):
        return float(np.mean(np.log(P[np.arange(len(kt)), kt] + 1e-300)))

    def _grad(self, P, F, E, n):
        return E - (F * P[None, :, :]).sum(axis=(1, 2)) / n

    # ---------- L-BFGS（书6.3.2） ----------
    def _two_loop(self, g, s_list, y_list):
        pairs = [(s, y) for s, y in zip(s_list, y_list)
                 if float(np.dot(y, s)) > 1e-12]      # 过滤曲率退化的修正对
        q = g.copy()
        alphas = []
        for s, y in reversed(pairs):
            rho = 1.0 / float(np.dot(y, s))
            alpha = rho * float(np.dot(s, q))
            alphas.append(alpha)
            q = q - alpha * y
        if pairs:
            s0, y0 = pairs[-1]
            gamma = float(np.dot(s0, y0)) / max(float(np.dot(y0, y0)), 1e-300)
        else:
            gamma = 1.0
        r = gamma * q
        for (s, y), alpha in zip(pairs, reversed(alphas)):
            rho = 1.0 / float(np.dot(y, s))
            beta = rho * float(np.dot(y, r))
            r = r + s * (alpha - beta)
        return r

    def _bfgs(self, F, kt, E, n):
        w = np.zeros(len(E))
        s_list, y_list = [], []
        for _ in range(self.max_iter):
            P = self._P_w(w, F)
            ll = self._loglik(P, kt, n)
            self.loglik_history_.append(ll)
            g = self._grad(P, F, E, n)
            if np.max(np.abs(g)) < self.tol:
                break
            d = self._two_loop(g, s_list, y_list)      # 最大化：d ≈ H·∇L
            if (not np.all(np.isfinite(d))) or float(np.dot(g, d)) <= 0:
                d = g.copy()                           # 方向保护：退回梯度上升
                s_list, y_list = [], []
            step = 1.0                                 # 回溯线搜索（Armijo）
            ok = False
            while step > 1e-16:
                wn = w + step * d
                Pn = self._P_w(wn, F)
                lln = self._loglik(Pn, kt, n)
                if lln >= ll + 1e-4 * step * float(np.dot(g, d)):
                    ok = True
                    break
                step *= 0.5
            if not ok:
                s_list, y_list = [], []
                continue
            gn = self._grad(Pn, F, E, n)
            s_list.append(wn - w)
            y_list.append(g - gn)                     # 使用负对数似然的曲率
            if len(s_list) > self.memory:
                s_list.pop(0)
                y_list.pop(0)
            w = wn
        return w

    # ---------- IIS（书6.3.1 算法6.1） ----------
    def _iis(self, F, kt, E, n):
        # The original IIS equation is monotone in delta.  Solve in log-space.
        with np.errstate(over="raise", invalid="raise"):
            sharp = F.sum(axis=0)
        if not np.all(np.isfinite(sharp)):
            raise ValueError("IIS feature sums must be finite")
        w = np.zeros(len(E))
        logP = self._logP_w(w, F)
        # Include initial and every updated model, not only stale pre-update scores.
        def loglik(logp):
            return float(np.mean(logp[np.arange(len(kt)), kt]))
        self.loglik_history_.append(loglik(logP))
        log_tol = np.log(self.tol)
        self.iis_zero_expectation_ = np.flatnonzero((E == 0) & np.any(F > 0, axis=(1, 2)))
        for _ in range(self.max_iter):
            if np.max(np.abs(self._grad(np.exp(logP), F, E, n))) <= self.tol:
                break
            delta = np.zeros(len(E))
            for i in range(len(E)):
                mask = F[i] > 0
                if not np.any(mask):
                    continue  # identically zero, not a meaningful feature
                # log(F_i P_w / n), with strictly positive feature support.
                mass = np.log(F[i][mask]) + logP[mask] - np.log(float(n))
                scale = float(np.max(sharp[mask]))
                rates = sharp[mask] / scale

                def log_expectation(step):
                    terms = mass + step * rates
                    largest = float(np.max(terms))
                    return largest + np.log(np.exp(terms - largest).sum())

                current = log_expectation(0.0)
                if E[i] == 0.0:
                    # Exact zero empirical mean with nonzero support has
                    # its optimum at minus infinity. Stop at a documented
                    # numerical tolerance rather than freeze the feature.
                    if current <= log_tol:
                        continue
                    target = min(log_tol, current - np.log(2.0))
                else:
                    target = np.log(E[i])
                if current == target:
                    continue
                lo, hi = -1.0, 1.0
                for _ in range(128):
                    if log_expectation(lo) <= target:
                        break
                    lo *= 2.0
                else:
                    raise FloatingPointError("IIS could not bracket lower root")
                for _ in range(128):
                    if log_expectation(hi) >= target:
                        break
                    hi *= 2.0
                else:
                    raise FloatingPointError("IIS could not bracket upper root")
                for _ in range(64):
                    mid = (lo + hi) / 2.0
                    if log_expectation(mid) < target:
                        lo = mid
                    else:
                        hi = mid
                delta[i] = ((lo + hi) / 2.0) / scale
            if not np.all(np.isfinite(delta)):
                raise FloatingPointError("IIS step is not finite")
            w = w + delta
            logP = self._logP_w(w, F)
            self.loglik_history_.append(loglik(logP))
        self.iis_converged_ = np.max(np.abs(self._grad(np.exp(logP), F, E, n))) <= self.tol
        return w

    # ---------- 预测 ----------
    def _feat_matrix(self, X):
        n = len(X)
        F = np.zeros((len(self.features_), n, len(self.classes_)))
        for i, f in enumerate(self.features_):
            for t in range(n):
                for k, c in enumerate(self.classes_):
                    F[i, t, k] = f(X[t], c)
        return F

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.all(np.isfinite(X)):
            raise ValueError("prediction inputs must be finite 2D arrays of matching width")
        F = self._feat_matrix(X)
        if not np.all(np.isfinite(F)):
            raise ValueError("feature functions must return finite values")
        return self._P_w(self.w_, F)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
