# -*- coding: utf-8 -*-
"""第19章 马尔可夫链蒙特卡罗法（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第19章。
"""
import numpy as np
import math


class MetropolisHastings(object):
    """Metropolis-Hastings 算法（书19.2）：高斯提议分布的随机游走采样。

    对称提议核 q(x,x') = N(x, σ²)，接受率（书式19.21）：
        α(x,x') = min{1, p(x')/p(x)}
    """

    def __init__(self, proposal_std=1.0):
        if not np.isscalar(proposal_std) or not np.isfinite(proposal_std) or proposal_std <= 0:
            raise ValueError("proposal_std must be a finite positive scalar")
        self.proposal_std = float(proposal_std)

    def fit(self, target_logpdf, init=None, y=None):
        """target_logpdf(x)：目标分布的对数密度。"""
        if not callable(target_logpdf):
            raise ValueError("target_logpdf must be callable")
        initial = np.zeros(1) if init is None else np.asarray(init, dtype=float)
        if initial.ndim != 1 or initial.size == 0 or not np.all(np.isfinite(initial)):
            raise ValueError("init must be a nonempty finite vector")
        initial_logpdf = float(target_logpdf(initial))
        if not math.isfinite(initial_logpdf):
            raise ValueError("initial state must have finite log density")
        self.target_logpdf = target_logpdf
        self.init_ = initial.copy()
        return self

    def sample(self, n, burn_in=0, thin=1):
        if (not isinstance(n, (int, np.integer)) or n < 1 or
                not isinstance(burn_in, (int, np.integer)) or burn_in < 0 or
                not isinstance(thin, (int, np.integer)) or thin < 1):
            raise ValueError("n and thin must be positive integers; burn_in nonnegative")
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        x = self.init_.copy()
        log_x = float(self.target_logpdf(x))
        if not math.isfinite(log_x):
            raise ValueError("initial state must have finite log density")
        n_total = burn_in + n * thin
        accepted = 0
        out = []
        for i in range(n_total):
            with np.errstate(over="ignore", invalid="ignore"):
                y = x + rng.randn(*x.shape) * self.proposal_std
            # Fixed-variance symmetric Gaussian random walk only.
            log_u = math.log(max(float(rng.rand()), np.finfo(float).tiny))
            if np.all(np.isfinite(y)):
                log_y = float(self.target_logpdf(y))
                if math.isfinite(log_y):
                    logr = log_y - log_x
                    if log_u < min(0.0, logr):
                        x = y
                        log_x = log_y
                        accepted += 1
            if i >= burn_in and (i - burn_in) % thin == 0:
                out.append(x.copy())
        self.accept_rate_ = accepted / float(n_total)
        return np.array(out)

    def predict(self, n, burn_in=0, thin=1):
        """返回 n 个样本（MCMC 无监督接口的贴近形式）。"""
        return self.sample(n, burn_in, thin)


class GibbsSampler(object):
    """单分量 Gibbs 采样（书19.3）：逐维从满条件分布采样。

    对二维高斯 (x1,x2)~N(0, [[1,ρ],[ρ,1]])：
        x1|x2 ~ N(ρ x2, 1-ρ²)，x2|x1 ~ N(ρ x1, 1-ρ²)。
    """

    def __init__(self, cond_samplers=None):
        self.cond_samplers = cond_samplers

    def fit(self, cond_samplers, init=None, y=None):
        """cond_samplers：列表，每维一个函数 f(x, rng) -> 该维新值。"""
        self.cond_samplers = cond_samplers
        self.init_ = np.zeros(len(cond_samplers)) if init is None \
            else np.asarray(init, dtype=float)
        return self

    def sample(self, n, burn_in=0, thin=1):
        rng = np.random.RandomState(42)
        x = self.init_.copy()
        d = len(x)
        n_total = burn_in + n * thin
        out = []
        for i in range(n_total):
            for j in range(d):                            # 逐分量轮换采样
                x[j] = self.cond_samplers[j](x, rng)
            if i >= burn_in and (i - burn_in) % thin == 0:
                out.append(x.copy())
        return np.array(out)

    def predict(self, n, burn_in=0, thin=1):
        return self.sample(n, burn_in, thin)
