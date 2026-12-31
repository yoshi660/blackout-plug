"""手探りの記憶から「穴はどこか」を推定し、次の動きを決めるニューラルネット。

  観測 (位置・力・姿勢) → GRU (触った記憶) ┬→ 推定: 穴の位置の確率マップ (25 x 25 マス)
                                          └→ 行動: 速度・押し付け力・ひねり・傾け
推定マップの要約 (平均・広がり・最有力の場所) は行動側にも渡す。
評価役 (critic) は学習時だけ使い、本当の穴の位置を見てよい。
"""

from __future__ import annotations

import torch
from torch import nn

from .env import ACT_DIM, OBS_DIM, PRIV_DIM

FEAT_DIM = 7


class BeliefGrid:
    def __init__(self, n: int = 25, half: float = 15e-3, device="cpu"):
        c = torch.linspace(-half, half, n, device=device)
        gy, gz = torch.meshgrid(c, c, indexing="ij")
        self.n, self.half = n, half
        self.centers = torch.stack([gy.flatten(), gz.flatten()], -1)

    def target(self, offset, sigma: float = 0.9e-3):
        """正解の位置を中心にぼかした確率マップ。"""
        d2 = (offset[..., None, :] - self.centers).square().sum(-1)
        return (-d2 / (2 * sigma**2)).softmax(-1)

    def features(self, logits, tip_yz):
        p = logits.softmax(-1)
        mean = p @ self.centers
        std = (p @ self.centers.square() - mean.square()).clamp(min=1e-10).sqrt()
        pmax, k = p.max(-1)
        feat = torch.cat([(mean - tip_yz) / 0.01, std / 0.01, (self.centers[k] - tip_yz) / 0.01, pmax[..., None]], -1)
        return feat, mean


def mlp(*sizes, out_gain=1.0):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        lin = nn.Linear(a, b)
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, out_gain if last else 2**0.5)
        nn.init.zeros_(lin.bias)
        layers += [lin] if last else [lin, nn.ELU()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
    def __init__(self, hidden: int = 192, grid: int = 25, use_belief: bool = True):
        super().__init__()
        self.hidden, self.use_belief = hidden, use_belief
        self.enc = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.ELU())
        self.gru = nn.GRUCell(128, hidden)
        self.belief = mlp(hidden, 256, grid * grid, out_gain=0.01)
        self.pi = mlp(hidden + OBS_DIM + FEAT_DIM, 192, 128, ACT_DIM, out_gain=0.01)
        self.v = mlp(OBS_DIM + PRIV_DIM + FEAT_DIM, 256, 256, 1)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.4))

    def remember(self, obs, h):
        """触った感触を記憶に加え、穴の位置の推定 (logits) を返す。"""
        h = self.gru(self.enc(obs), h)
        logits = self.belief(h)
        return h, logits if self.use_belief else torch.zeros_like(logits)  # 比較実験: 推定なし (どこも同じ確率)

    def dist(self, obs, h, feat):
        mean = self.pi(torch.cat([h, obs, feat], -1))
        return torch.distributions.Normal(mean, self.log_std.clamp(-2.5, 0.3).exp().expand_as(mean))

    def value(self, obs, priv, feat):
        return self.v(torch.cat([obs, priv, feat], -1)).squeeze(-1)


class Policy:
    """学習後の実行用。ロボットが知り得る情報だけで動く。"""

    def __init__(self, agent: Agent, n: int, device="cpu", stochastic: bool = False):
        self.agent, self.grid = agent.eval(), BeliefGrid(device=device)
        self.h = torch.zeros(n, agent.hidden, device=device)
        self.stochastic = stochastic

    def reset(self, idx):
        self.h[idx] = 0.0

    @torch.no_grad()
    def act(self, obs, tip_yz):
        self.h, self.logits = self.agent.remember(obs, self.h)
        feat, self.estimate = self.grid.features(self.logits, tip_yz)
        d = self.agent.dist(obs, self.h, feat)
        return d.sample() if self.stochastic else d.mean


def load_agent(path, device="cpu") -> tuple[Agent, dict]:
    ck = torch.load(path, map_location=device, weights_only=True)
    agent = Agent(**ck["net"]).to(device)
    agent.load_state_dict(ck["agent"])
    return agent, ck
