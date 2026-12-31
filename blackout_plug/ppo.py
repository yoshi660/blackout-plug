"""記憶つき PPO。行動の強化学習と、穴の位置推定の教師あり学習を同時に行う。

ロボットが自分で集めた「触った記録」で推定器を育て、推定器が良くなると探り方も良くなる。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .env import PlugEnv
from .nets import Agent, BeliefGrid, Policy


@dataclass
class PPOConfig:
    iters: int = 400
    horizon: int = 32
    epochs: int = 4
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 5e-4
    kl_target: float = 0.012
    ent: float = 0.003
    vf: float = 1.0
    belief: float = 0.3
    bound: float = 0.02
    grad_clip: float = 1.0
    offset_start: float = 3e-3  # 易しい課題から始める (穴のずれ ±3 mm)
    offset_step: float = 0.5e-3
    save_every: int = 25
    max_minutes: float = 1e9


class Trainer:
    def __init__(self, env: PlugEnv, cfg: PPOConfig, out: str | Path, seed: int = 0, use_belief: bool = True):
        torch.manual_seed(seed)
        self.env, self.cfg, self.dev = env, cfg, env.dev
        self.agent = Agent(use_belief=use_belief).to(self.dev)
        self.grid = BeliefGrid(device=self.dev)
        self.opt = torch.optim.Adam(self.agent.parameters(), lr=cfg.lr, eps=1e-5)
        self.lr, self.it, self.succ, self.steps, self.log, self.win = cfg.lr, 0, 0.0, 0, [], [0, 0]
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.offset_goal = env.cfg.offset_max
        env.offset_now = min(cfg.offset_start, self.offset_goal)
        env.reset_all()
        env.stagger()
        self.obs = env.observe()
        self.h = torch.zeros(env.n, self.agent.hidden, device=self.dev)

    # ---- 保存と再開 ---------------------------------------------------------------
    def save(self, name="last.pt"):
        ck = dict(agent=self.agent.state_dict(), opt=self.opt.state_dict(), net=dict(hidden=self.agent.hidden, use_belief=self.agent.use_belief),
                  it=self.it, lr=self.lr, succ=self.succ, steps=self.steps, offset_now=self.env.offset_now,
                  ppo=asdict(self.cfg))
        torch.save(ck, self.out / name)
        (self.out / "log.json").write_text(json.dumps(self.log))

    def resume(self, path):
        ck = torch.load(path, map_location=self.dev, weights_only=True)
        self.agent.load_state_dict(ck["agent"])
        self.opt.load_state_dict(ck["opt"])
        self.it, self.lr, self.succ, self.steps = ck["it"], ck["lr"], ck["succ"], ck["steps"]
        self.env.offset_now = ck["offset_now"]
        self.obs = self.env.reset_all()
        old = Path(path).parent / "log.json"
        self.log = json.loads(old.read_text()) if old.exists() else []

    # ---- データ集め ----------------------------------------------------------------
    @torch.no_grad()
    def rollout(self):
        c, e, A = self.cfg, self.env, self.agent
        buf = {k: [] for k in ("obs", "priv", "feat", "act", "logp", "mu", "val", "rew", "done", "off")}
        h0, stats = self.h.clone(), []
        for _ in range(c.horizon):
            obs, priv, off = self.obs, e.privileged(), e.offset.clone()
            self.h, logits = A.remember(obs, self.h)
            feat, est = self.grid.features(logits, e.tip_yz())
            d = A.dist(obs, self.h, feat)
            act = d.sample()
            val = A.value(obs, priv, feat)
            rew, done, info = e.step(act)
            for k, v in zip(buf, (obs, priv, feat, act, d.log_prob(act).sum(-1), d.mean, val, rew, done, off)):
                buf[k].append(v)
            idx = done.nonzero().squeeze(-1)
            if len(idx):
                err = (est[idx] - info["offset"][idx]).norm(dim=-1) * 1e3
                stats.append(torch.stack([info["success"][idx].float(), info["time"][idx].float(),
                                          info["peak"][idx], err, info["bad"][idx].float()], -1))
                e.reset(idx)
                self.h[idx] = 0.0
            self.obs = e.observe()
        b = {k: torch.stack(v) for k, v in buf.items()}
        feat, _ = self.grid.features(A.remember(self.obs, self.h)[1], e.tip_yz())
        last = A.value(self.obs, e.privileged(), feat)
        adv, g = torch.zeros_like(b["rew"]), torch.zeros_like(last)
        for t in reversed(range(c.horizon)):
            nd = (~b["done"][t]).float()
            nxt = last if t == c.horizon - 1 else b["val"][t + 1]
            g = b["rew"][t] + c.gamma * nxt * nd - b["val"][t] + c.gamma * c.lam * nd * g
            adv[t] = g
        b["adv"], b["ret"], b["h0"] = adv, adv + b["val"], h0
        self.steps += c.horizon * e.n
        return b, torch.cat(stats) if stats else torch.zeros(0, 5, device=self.dev)

    # ---- 更新 ----------------------------------------------------------------------
    def update(self, b):
        c, A, n = self.cfg, self.agent, self.env.n
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
        std0 = A.log_std.clamp(-2.5, 0.3).exp().detach()
        tot = dict(pi=0.0, v=0.0, bel=0.0, kl=0.0)
        for _ in range(c.epochs):
            for mb in torch.randperm(n, device=self.dev).chunk(c.minibatches):
                h, hs, ls = b["h0"][mb], [], []
                for t in range(c.horizon):
                    h, logits = A.remember(b["obs"][t, mb], h)
                    hs.append(h)
                    ls.append(logits)
                    h = h * (~b["done"][t, mb])[:, None]
                hs, ls = torch.stack(hs), torch.stack(ls)
                obs, feat, act = b["obs"][:, mb], b["feat"][:, mb], b["act"][:, mb]
                d = A.dist(obs, hs, feat)
                ratio = (d.log_prob(act).sum(-1) - b["logp"][:, mb]).exp()
                a = adv[:, mb]
                l_pi = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v, v0, ret = A.value(obs, b["priv"][:, mb], feat), b["val"][:, mb], b["ret"][:, mb]
                vc = v0 + (v - v0).clamp(-c.clip, c.clip)
                l_v = 0.5 * torch.max((v - ret).square(), (vc - ret).square()).mean()
                l_b = -(self.grid.target(b["off"][:, mb]) * ls.log_softmax(-1)).sum(-1).mean()
                l_lim = (d.mean.abs() - 1.0).clamp(min=0).square().sum(-1).mean()
                loss = l_pi + c.vf * l_v + c.belief * l_b + c.bound * l_lim - c.ent * d.entropy().sum(-1).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(A.parameters(), c.grad_clip)
                with torch.no_grad():
                    s = d.stddev[0, 0]
                    kl = ((s / std0).log() + (std0**2 + (b["mu"][:, mb] - d.mean) ** 2) / (2 * s**2) - 0.5).sum(-1).mean()
                    if kl > 2 * c.kl_target:
                        self.lr = max(1e-5, self.lr / 1.5)
                    elif kl < 0.5 * c.kl_target:
                        self.lr = min(1e-3, self.lr * 1.5)
                    self.opt.param_groups[0]["lr"] = self.lr
                self.opt.step()
                for k, x in zip(tot, (l_pi, l_v, l_b, kl)):
                    tot[k] += x.detach()
        return {k: float(x) / (c.epochs * c.minibatches) for k, x in tot.items()}

    def level(self, n, ok):
        """今の難しさで環境数ぶんの試行がたまるごとに、成功率を見て穴のずれの範囲を変える。"""
        self.win[0] += n
        self.win[1] += ok
        if self.win[0] < self.env.n:
            return
        self.succ, self.win = self.win[1] / self.win[0], [0, 0]
        e, c = self.env, self.cfg
        if self.succ > 0.8:
            e.offset_now = min(self.offset_goal, e.offset_now + c.offset_step)
        elif self.succ < 0.5:
            e.offset_now = max(min(c.offset_start, self.offset_goal), e.offset_now - c.offset_step)

    # ---- 全体 ----------------------------------------------------------------------
    def train(self):
        c, t0 = self.cfg, time.time()
        m0 = self.log[-1]["min"] if self.log else 0.0
        while self.it < c.iters and (time.time() - t0) / 60 < c.max_minutes:
            t1 = time.time()
            b, st = self.rollout()
            t2 = time.time()
            loss = self.update(b)
            self.it += 1
            if len(st):
                s = st.mean(0).tolist()
                ok = st[:, 0] > 0
                self.level(len(st), int(ok.sum()))
                t_ok = st[ok, 1].mean().item() if ok.any() else float("nan")
            else:
                s, t_ok = [float("nan")] * 5, float("nan")
            row = dict(it=self.it, steps=self.steps, min=round(m0 + (time.time() - t0) / 60, 2), succ=round(s[0], 3),
                       t_ok=round(t_ok, 2), offset=round(self.env.offset_now * 1e3, 2), peak=round(s[2], 1),
                       est_err=round(s[3], 2), bad=round(s[4], 4), rew=round(float(b["rew"].mean()), 4),
                       std=round(float(self.agent.log_std.detach().exp().mean()), 3), lr=self.lr,
                       fps=int(c.horizon * self.env.n / (t2 - t1)), upd=round(time.time() - t2, 2),
                       **{k: round(v, 4) for k, v in loss.items()})
            self.log.append(row)
            if self.it % 5 == 0 or self.it <= 3:
                print(" ".join(f"{k}={v:.2g}" if k == "lr" else f"{k}={v}" for k, v in row.items()), flush=True)
            if self.it % c.save_every == 0:
                self.save()
        self.save()
        return self.agent


class PolicyActor:
    """学習した方策を evaluate で使える形にする。"""

    def __init__(self, env, agent, stochastic=False):
        self.env, self.p = env, Policy(agent, env.n, env.dev, stochastic)

    def __call__(self, obs):
        return self.p.act(obs, self.env.tip_yz())

    def reset(self, idx):
        self.p.reset(idx)


@torch.no_grad()
def evaluate(env: PlugEnv, actor, episodes: int, offset: float | None = None) -> dict:
    """各環境で同じ回数ずつ試し、成功率・時間・最大接触力を集計する。actor(obs) -> action"""
    if offset is not None:
        env.offset_now = offset
    per = max(1, episodes // env.n)
    left = torch.full((env.n,), per, device=env.dev)
    obs, rows = env.reset_all(), []
    actor.reset(torch.arange(env.n, device=env.dev))
    while (left > 0).any():
        _, done, info = env.step(actor(obs))
        idx = done.nonzero().squeeze(-1)
        if len(idx):
            keep = idx[left[idx] > 0]
            rows.append(torch.stack([info["success"][keep].float(), info["time"][keep].float(), info["peak"][keep],
                                     info["bad"][keep].float(), info["offset"][keep, 0], info["offset"][keep, 1]], -1).cpu())
            left[idx] -= 1
            env.reset(idx)
            actor.reset(idx)
        obs = env.observe()
    r = torch.cat(rows)
    ok = r[:, 0] > 0
    t = r[ok, 1]
    q = lambda x, p: round(x.quantile(p).item(), 2) if len(x) else None
    return dict(n=len(r), success=round(ok.float().mean().item(), 4), time_median=q(t, 0.5), time_p90=q(t, 0.9),
                peak_median=q(r[:, 2], 0.5), peak_p95=q(r[:, 2], 0.95), bad=round(r[:, 3].mean().item(), 4), rows=r)
