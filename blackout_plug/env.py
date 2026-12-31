"""手探りでコンセントを探して挿す課題 (強化学習の環境)。

ロボットに分かるのは「だいたいこの辺」という壁の位置と、手先の位置、手首の力だけ。
カメラはない。本当の穴は、思っている位置から最大 ±offset_max ずれている。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .control import Controller, Gains, quat_mat, rot_error, rot_x, rot_y
from .scene import BLADE_L, HOUSING, PLUG_MASS

ACT_DIM = 5  # 面内の速度 y, z / 押し付け力 / ひねり速度 / 傾け速度
OBS_DIM = 31
PRIV_DIM = 10


@dataclass(frozen=True)
class EnvConfig:
    decim: int = 25  # AI の判断 1 回あたりの物理ステップ (2 ms x 25 = 20 Hz)
    max_steps: int = 200  # 制限時間 10 秒
    offset_max: float = 12e-3  # 穴の位置のずれ (y, z それぞれ) [m]
    dist_err: float = 3e-3  # 壁までの距離の誤差 [m]
    tilt_max: float = 0.026  # 壁の傾き 1.5 度
    roll_max: float = 0.052  # コンセントのひねり 3 度
    gap: float = 8e-3  # 開始時の壁との距離 [m]
    v_max: float = 0.04  # 面内の速度指令の上限 [m/s]
    lead_max: float = 5e-3  # 目標位置が刃先より先行できる距離 [m]
    f_range: tuple[float, float] = (-4.0, 15.0)  # 押し付け力の指令範囲 [N]
    f_tau: float = 0.03  # 力指令のなまし時定数 [s]
    rot_rate: tuple[float, float] = (0.35, 1.0)  # ひねり・傾けの速度の上限 [rad/s]
    rot_lim: tuple[float, float] = (0.15, 0.26)  # ひねり 8.6 度, 傾け 15 度
    friction: tuple[float, float] = (0.15, 0.45)
    noise_f: float = 0.1  # 力覚センサの雑音 [N]
    noise_t: float = 0.003  # [Nm]
    bias_f: float = 0.2  # センサの零点ずれ [N]
    bias_t: float = 0.005
    success_depth: float = 15.5e-3  # 刃 17 mm のうち、ここまで入れば成功
    f_soft: float = 15.0  # これを超える接触力は減点 [N]
    range_max: float = 24e-3  # 探索範囲を外れたら打ち切り [m]
    gains: Gains = field(default_factory=Gains)


def small_quat(rv: torch.Tensor) -> torch.Tensor:
    """小さな回転ベクトル → クォータニオン (w, x, y, z)。"""
    q = torch.cat([torch.ones_like(rv[:, :1]), 0.5 * rv], -1)
    return q / q.norm(dim=-1, keepdim=True)


class PlugEnv:
    def __init__(self, sim, bank, cfg: EnvConfig = EnvConfig(), seed: int = 0):
        self.sim, self.bank, self.cfg = sim, bank, cfg
        self.n, self.dev = sim.nworld, sim.device
        self.ctl = Controller(cfg.gains, self.dev)
        self.rng = torch.Generator(self.dev).manual_seed(seed)
        self.offset_now = cfg.offset_max  # 学習中はカリキュラムで変える
        z = lambda *s: torch.zeros(self.n, *s, device=self.dev)
        self.b = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.t = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.nominal, self.p_des, self.out_pos, self.out_mat = z(3), z(3), z(3), z(3, 3)
        self.offset, self.mu, self.sbias = z(2), z(), z(6)
        self.f_push, self.rot_des, self.act = z(), z(2), z(ACT_DIM)
        self.wrench, self.vel, self.peak = z(2, 6), z(3), z()
        self.phi = z()
        lever = HOUSING[0] + BLADE_L  # 刃先からプラグ重心までの距離
        self.weight = torch.tensor([0, 0, PLUG_MASS * 9.81, 0, lever * PLUG_MASS * 9.81, 0], device=self.dev)
        self.reset_all()

    # ---- 乱数 ----------------------------------------------------------------
    def _u(self, k, *s):
        return 2 * torch.rand(k, *s, generator=self.rng, device=self.dev) - 1

    def _randn(self, *s):
        return torch.randn(*s, generator=self.rng, device=self.dev)

    # ---- リセット --------------------------------------------------------------
    def reset_all(self):
        self.reset(torch.arange(self.n, device=self.dev))
        return self.observe()

    def stagger(self):
        """学習開始時に終了時刻をばらし、全環境が同時にリセットされるのを防ぐ。"""
        self.t[:] = torch.randint(0, self.cfg.max_steps // 2, (self.n,), generator=self.rng, device=self.dev)

    def reset(self, idx, offset=None, friction=None):
        c, k = self.cfg, len(idx)
        if k == 0:
            return
        b = torch.randint(len(self.bank["q"]), (k,), generator=self.rng, device=self.dev)
        off = self._u(k, 2) * self.offset_now if offset is None else offset.to(self.dev)
        lo, hi = c.friction
        mu = lo + (hi - lo) * (self._u(k) + 1) / 2 if friction is None else friction.to(self.dev)
        tip = self.bank["tip_pos"][b]
        nominal = tip.clone()
        nominal[:, 0] += c.gap
        pos = nominal.clone()
        pos[:, 0] += self._u(k) * c.dist_err
        pos[:, 1:] += off
        quat = small_quat(self._u(k, 3) * torch.tensor([c.roll_max, c.tilt_max, c.tilt_max], device=self.dev))
        self.sim.reset(idx, self.bank, b, pos, quat, mu)
        self.b[idx], self.t[idx], self.offset[idx], self.mu[idx] = b, 0, off, mu
        self.nominal[idx], self.p_des[idx], self.out_pos[idx], self.out_mat[idx] = nominal, tip, pos, quat_mat(quat)
        self.f_push[idx], self.rot_des[idx], self.act[idx] = 0.0, 0.0, 0.0
        self.wrench[idx], self.vel[idx], self.peak[idx] = 0.0, 0.0, 0.0
        scale = torch.tensor([c.bias_f] * 3 + [c.bias_t] * 3, device=self.dev)
        self.sbias[idx] = self._randn(k, 6) * scale
        self.phi[idx] = self._potential()[idx]

    # ---- 観測 ------------------------------------------------------------------
    def tip_in_outlet(self):
        """刃先の位置をコンセント座標で表す (x が挿入の深さ)。"""
        return torch.einsum("nji,nj->ni", self.out_mat, self.sim.tip_pos - self.out_pos)

    def tip_yz(self):
        """思っている穴の位置から見た刃先の位置 (ロボットが知っている量)。"""
        return (self.sim.tip_pos - self.nominal)[:, 1:]

    def observe(self):
        c, s = self.cfg, self.sim
        noise = torch.tensor([c.noise_f] * 3 + [c.noise_t] * 3, device=self.dev)
        w = self.wrench + self.sbias[:, None] + self._randn(self.n, 2, 6) * noise
        w = w / torch.tensor([5.0] * 3 + [0.05] * 3, device=self.dev)
        eye = torch.eye(3, device=self.dev).expand(self.n, 3, 3)
        obs = torch.cat([
            (s.tip_pos - self.nominal) / 0.01,
            (self.p_des - s.tip_pos)[:, 1:] / 0.005,
            self.vel / 0.05,
            w.flatten(1).clamp(-6, 6),
            rot_error(eye, s.tip_mat) / 0.05,
            self.rot_des / 0.1,
            self.act,
            self.t[:, None] / c.max_steps,
        ], -1)
        return obs

    def privileged(self):
        """学習時の評価役 (critic) だけが見る正解情報。"""
        tip = self.tip_in_outlet()
        return torch.cat([
            tip / 0.01, tip[:, 1:].abs().clamp(max=2e-3) / 1e-3,
            rot_error(self.out_mat, self.sim.tip_mat) / 0.05,
            self.mu[:, None] / 0.3, self.f_push[:, None] / 10.0], -1)

    def _potential(self):
        """穴に近いほど、深く挿さるほど高い値。報酬はこの増加分で与える。"""
        tip = self.tip_in_outlet()
        e = tip[:, 1:].norm(dim=-1).clamp(max=0.03)
        return -e / 0.01 + 4.0 * tip[:, 0].clamp(0, BLADE_L) / BLADE_L

    # ---- 1 判断ぶん進める ----------------------------------------------------------
    def step(self, action):
        c, s = self.cfg, self.sim
        a = action.clamp(-1, 1)
        d_act = (a - self.act).square().sum(-1)
        self.act = a
        f_goal = c.f_range[0] + (a[:, 2] + 1) / 2 * (c.f_range[1] - c.f_range[0])
        dp = a[:, :2] * c.v_max * s.dt
        drot = a[:, 3:5] * torch.tensor(c.rot_rate, device=self.dev) * s.dt
        rlim = torch.tensor(c.rot_lim, device=self.dev)
        alpha = s.dt / (c.f_tau + s.dt)
        q_rest = self.bank["q"][self.b]
        half, acc = c.decim // 2, torch.zeros_like(self.wrench)
        peak = torch.zeros_like(self.peak)
        for k in range(c.decim):
            self.f_push = self.f_push + alpha * (f_goal - self.f_push)
            self.rot_des = torch.maximum(torch.minimum(self.rot_des + drot, rlim), -rlim)
            R_des = rot_x(self.rot_des[:, 0]) @ rot_y(self.rot_des[:, 1])
            yz = s.tip_pos[:, 1:]
            self.p_des[:, 1:] = yz + (self.p_des[:, 1:] + dp - yz).clamp(-c.lead_max, c.lead_max)
            tau, self.vel = self.ctl(s, q_rest, self.p_des, R_des, self.f_push)
            s.ctrl[:] = tau
            s.step()
            w = s.sensor - self.weight
            acc[:, 0 if k < half else 1] += w
            peak = torch.maximum(peak, w[:, :3].norm(dim=-1))
        acc[:, 0] /= half
        acc[:, 1] /= c.decim - half
        self.wrench = acc
        self.peak = torch.maximum(self.peak, peak)
        self.t += 1

        tip = self.tip_in_outlet()
        success = tip[:, 0] > c.success_depth
        bad = ~torch.isfinite(s.qpos).all(-1) | ~torch.isfinite(tip).all(-1)
        out = self.tip_yz().abs().amax(-1) > c.range_max
        timeout = self.t >= c.max_steps
        done = success | bad | out | timeout

        phi = self._potential()
        reward = (phi - self.phi) - 0.02
        reward = reward - 0.02 * (peak - c.f_soft).clamp(0, 50) - 0.002 * d_act
        reward = reward + 5.0 * success - 2.0 * (out & ~success)
        reward = torch.where(bad, torch.full_like(reward, -2.0), reward)
        self.phi = phi
        info = dict(success=success, out=out, bad=bad, time=self.t * c.decim * s.dt,
                    peak=self.peak.clone(), depth=tip[:, 0].clone(), offset=self.offset.clone())
        return reward, done, info
