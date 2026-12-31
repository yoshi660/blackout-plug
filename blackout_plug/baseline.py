"""AI を使わない比較対象: らせん探索。

壁に軽く押し当てたまま、思っている位置を中心にらせん状になぞる。
刃が穴に落ちたら (前進したら) その場で強く押し込む。産業用ロボットの定番の方法。
"""

from __future__ import annotations

import math

import torch

from .nets import BeliefGrid


class SpiralSearch:
    def __init__(self, env, pitch: float = 0.8e-3, speed: float = 0.03, push: float = 5.0, press: float = 12.0):
        self.env, self.pitch, self.speed, self.push, self.press = env, pitch, speed, push, press
        n, dev = env.n, env.dev
        self.s = torch.zeros(n, device=dev)  # らせんに沿って進んだ長さ
        self.x0 = torch.full((n,), float("nan"), device=dev)  # 壁に触れた位置
        self.hold = torch.zeros(n, 2, device=dev)
        self.found = torch.zeros(n, dtype=torch.bool, device=dev)
        self.k = torch.zeros(n, device=dev)

    def reset(self, idx):
        self.s[idx], self.x0[idx], self.found[idx], self.k[idx] = 0.0, float("nan"), False, 0.0

    def act(self):
        e, c = self.env, self.env.cfg
        dt = c.decim * e.sim.dt
        x = (e.sim.tip_pos - e.nominal)[:, 0]
        yz = e.tip_yz()
        touch = e.wrench[:, 1, 0] > 0.6 * self.push
        self.x0 = torch.where(self.x0.isnan() & touch, x, self.x0)
        contact = ~self.x0.isnan()

        newly = contact & ~self.found & (x - self.x0 > 0.8e-3)
        self.hold[newly] = yz[newly]
        self.found |= newly
        self.k = torch.where(self.found, self.k + 1, self.k)

        self.s = torch.where(contact & ~self.found, self.s + self.speed * dt, self.s)
        a = self.pitch / (2 * math.pi)
        th = (2 * self.s / a).sqrt()
        ref = torch.stack([a * th * th.cos(), a * th * th.sin()], -1)
        # 入り始めたら、小さく揺すりながら押し込む
        w = 2 * math.pi * 2.0 * self.k * dt
        wig = 0.5e-3 * torch.stack([w.sin(), (0.7 * w).cos()], -1)
        ref = torch.where(self.found[:, None], self.hold + wig, ref)

        v = (ref - (e.p_des - e.nominal)[:, 1:]) / dt
        force = torch.where(self.found, self.press, self.push)
        lo, hi = c.f_range
        act = torch.zeros(e.n, 5, device=e.dev)
        act[:, :2] = v / c.v_max
        act[:, 2] = 2 * (force - lo) / (hi - lo) - 1
        return act.clamp(-1, 1)


class SweepSearch:
    """人が決めた探し方: プラグを傾け、刃の角で左右に往復しながら壁をなぞる。

    agent なし: 刃が引っかかって止まったら、傾きを戻しながら上下に揺すって押し込む (学習なし)。
    agent あり: 手の感触から穴の位置を推定する AI を使い、確率が絞れたらその場所へ移って押し込む。
    """

    def __init__(self, env, agent=None, speed=0.04, push=7.0, press=12.0, tilt=0.21, sure=2.2e-3):
        self.env, self.agent = env, agent
        self.speed, self.push, self.press, self.tilt, self.sure = speed, push, press, tilt, sure
        n, dev = env.n, env.dev
        z = lambda *s: torch.zeros(n, *s, device=dev)
        self.s, self.k, self.stuck, self.wait = z(), z(), z(), z()
        self.touch, self.insert = z().bool(), z().bool()
        self.x0, self.hold, self.last = z(), z(2), z(2)
        self.path = self._path().to(dev)
        if agent is not None:
            self.grid, self.h = BeliefGrid(device=dev), z(agent.hidden)

    @staticmethod
    def _path(y=12.5e-3, rows=(-11.5e-3, -5.5e-3, 0.5e-3, 6.5e-3), step=0.25e-3):
        """中央 → 左下 → 上へ折り返しながら 4 段。傾けた刃は、1 段で高さ約 7 mm ぶんを探れる。"""
        pts = [(0.0, 0.0)]
        for i, r in enumerate(rows):
            pts += [(-y, r), (y, r)] if i % 2 == 0 else [(y, r), (-y, r)]
        pts.append((0.0, 0.0))
        p = torch.tensor(pts)
        seg = [a + (b - a) * torch.arange(0, 1, step / float((b - a).norm()))[:, None] for a, b in zip(p[:-1], p[1:])]
        return torch.cat(seg)

    def reset(self, idx):
        for v in (self.s, self.k, self.stuck, self.wait, self.x0, self.hold, self.last):
            v[idx] = 0.0
        self.touch[idx], self.insert[idx] = False, False
        if self.agent is not None:
            self.h[idx] = 0.0

    @torch.no_grad()
    def act(self, obs=None):
        e, c = self.env, self.env.cfg
        dt = c.decim * e.sim.dt
        yz, x = e.tip_yz(), (e.sim.tip_pos - e.nominal)[:, 0]
        first = ~self.touch & (e.wrench[:, 1, 0] > 2.0)
        self.x0 = torch.where(first, x, self.x0)
        self.touch |= first
        deep = x - self.x0

        # 引っかかって止まっているか
        slow = (yz - self.last).norm(dim=-1) < 0.25 * self.speed * dt
        self.last = yz.clone()
        self.stuck = torch.where(slow & self.touch, self.stuck + 1, torch.zeros_like(self.stuck))
        self.wait = (self.wait - 1).clamp(min=0)

        if self.agent is not None:
            self.h, logits = self.agent.remember(obs, self.h)
            feat, mean = self.grid.features(logits, yz)
            go = (feat[:, 2:4].amax(-1) * 0.01 < self.sure) & self.touch
        else:
            mean, go = yz, (self.stuck >= 3) | (deep > 1.2e-3)
        start = go & ~self.insert & (self.wait == 0)
        self.hold = torch.where(start[:, None], mean, self.hold)
        self.k = torch.where(start, torch.zeros_like(self.k), self.k + 1)
        # 1.6 秒たっても入らなければ、なぞる動きに戻る
        fail = self.insert & (self.k > 32) & (deep < 2.5e-3)
        self.insert = (self.insert | start) & ~fail
        self.wait = torch.where(fail, torch.full_like(self.wait, 8.0), self.wait)

        # なぞる: 刃が追いついている間だけ先へ進む。止まったままなら 0.5 秒後に乗り越える
        ref = self.path[(self.s / 0.25e-3).long() % len(self.path)]
        ahead = (ref - yz).norm(dim=-1) < 4.5e-3
        move = self.touch & ~self.insert & (ahead | (self.stuck > 10))
        self.s = torch.where(move, self.s + self.speed * dt, self.s)

        w = 2 * math.pi * self.k * dt
        if self.agent is not None:
            shake = 0.6e-3 * torch.stack([(2.0 * w).sin(), (1.4 * w).cos()], -1)
            ref_in = mean + shake
        else:
            shake = torch.stack([0.5e-3 * (2.0 * w).sin(), 4.5e-3 * (0.8 * w).sin()], -1)
            ref_in = self.hold + shake
        ref_in = torch.where((deep > 2.5e-3)[:, None], yz + 0.3e-3 * torch.stack([(2 * w).sin(), (1.4 * w).cos()], -1), ref_in)
        ref = torch.where(self.insert[:, None], ref_in, ref)
        v = (ref - (e.p_des - e.nominal)[:, 1:]) / dt
        n = v.norm(dim=-1, keepdim=True)
        v = v * (c.v_max / n.clamp(min=c.v_max))

        force = torch.where(self.insert & (deep > 2.0e-3), self.press, self.push)
        goal = torch.where(self.insert, 0.0, self.tilt)
        lo, hi = c.f_range
        a = torch.zeros(e.n, 5, device=e.dev)
        a[:, :2] = v / c.v_max
        a[:, 2] = 2 * (force - lo) / (hi - lo) - 1
        a[:, 3] = -e.rot_des[:, 0] / dt / c.rot_rate[0]
        a[:, 4] = (goal - e.rot_des[:, 1]) / dt / c.rot_rate[1]
        return a.clamp(-1, 1)

    __call__ = act
