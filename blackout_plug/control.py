"""手先の力・インピーダンス制御 (関節トルク指令)。

  挿入方向 (x)   : 押し付け力を指令する力制御。速度に比例したブレーキで暴走を防ぐ
  面内 (y, z)    : 目標位置へばねで引かれるインピーダンス制御。壁に当たっても突っ張らない
  姿勢           : 弱いばねで保持し、穴の縁に当たると自然に倣う

  tau = Jp^T F + Jr^T T + (重力・コリオリ補償) + (余った 1 自由度の姿勢維持)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .scene import TORQUE_LIMIT


@dataclass(frozen=True)
class Gains:
    kp_t: float = 1200.0  # 面内のばね [N/m]
    kd_t: float = 100.0  # 面内のブレーキ [Ns/m]
    kd_n: float = 200.0  # 挿入方向のブレーキ [Ns/m]
    kp_r: float = 10.0  # 姿勢のばね [Nm/rad]
    kd_r: float = 2.2  # 姿勢のブレーキ [Nms/rad]
    kp_q: float = 3.0  # 肘の姿勢維持 [Nm/rad]
    kd_q: float = 0.5


def quat_mat(q: torch.Tensor) -> torch.Tensor:
    """クォータニオン (w, x, y, z) → 回転行列。"""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s, o, z = a.cos(), a.sin(), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([o, z, z, z, c, -s, z, s, c], -1).view(*a.shape, 3, 3)


def rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s, o, z = a.cos(), a.sin(), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(*a.shape, 3, 3)


def rot_error(R: torch.Tensor, R_des: torch.Tensor) -> torch.Tensor:
    """R を R_des へ回す小さな回転ベクトル (ワールド座標)。"""
    return 0.5 * torch.cross(R, R_des, dim=-2).sum(-1)


class Controller:
    def __init__(self, gains: Gains = Gains(), device="cpu"):
        self.g = gains
        self.limit = torch.tensor(TORQUE_LIMIT, device=device)

    def __call__(self, sim, q_rest, p_des, R_des, f_push):
        g = self.g
        Jp = torch.cross(sim.xaxis, sim.tip_pos[:, None] - sim.xanchor, dim=-1)  # (N, 7, 3)
        Jr = sim.xaxis
        v = torch.einsum("nij,ni->nj", Jp, sim.qvel)
        w = torch.einsum("nij,ni->nj", Jr, sim.qvel)
        F = g.kp_t * (p_des - sim.tip_pos) - g.kd_t * v
        F[:, 0] = f_push - g.kd_n * v[:, 0]
        T = g.kp_r * rot_error(sim.tip_mat, R_des) - g.kd_r * w
        tau = torch.einsum("nij,nj->ni", Jp, F) + torch.einsum("nij,nj->ni", Jr, T)
        tau = tau + sim.bias + g.kp_q * (q_rest - sim.qpos) - g.kd_q * sim.qvel
        return tau.clamp(-self.limit, self.limit), v
