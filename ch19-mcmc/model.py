# -*- coding: utf-8 -*-
"""第19章 马尔可夫链蒙特卡罗法（纯 NumPy 实现）。

参考：《统计学习方法》(第2版) 第19章。
"""
import numpy as np


class MetropolisHastings(object):
    """Metropolis-Hastings 算法（书19.2）：高斯提议分布的随机游走采样。

    对称提议核 q(x,x') = N(x, σ²)，接受率（书式19.21）：
        α(x,x') = min{1, p(x')/p(x)}
    """

    def __init__(self, proposal_std=1.0):
        self.proposal_std = proposal_std

    def fit(self, target_logpdf, init=None, y=None):
        """target_logpdf(x)：目标分布的对数密度。"""
        self.target_logpdf = target_logpdf
        self.init_ = np.zeros(1) if init is None else np.asarray(init, dtype=float)
        return self

    def sample(self, n, burn_in=0, thin=1):
        rng = np.random.RandomState(42)        # 接口约定：固定随机种子
        x = self.init_.copy()
        n_total = burn_in + n * thin
        accepted = 0
        out = []
        for i in range(n_total):
            y = x + rng.randn(*x.shape) * self.proposal_std   # 提议（对称）
            logr = float(self.target_logpdf(y) - self.target_logpdf(x))
            if np.log(rng.rand()) < min(0.0, logr):           # 书式19.21
                x = y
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
