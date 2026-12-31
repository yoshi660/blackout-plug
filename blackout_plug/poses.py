"""逆運動学で「プラグをコンセントの手前に構えた姿勢」を求める。"""

from __future__ import annotations

import mujoco
import numpy as np

# 壁の横に立ち、腕を壁沿いに伸ばして構える姿勢 (関節の可動限界まで約 0.9 rad)
Q_SEED = np.array([-0.66, 0.25, -0.40, -1.98, 1.95, 1.92, -1.48])
HOME_TIP = np.array([0.50, -0.50, 0.40])


def rot_error(R: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """R を R_des へ回す小さな回転ベクトル (ワールド座標)。"""
    return 0.5 * sum(np.cross(R[:, k], R_des[:, k]) for k in range(3))


def solve_ik(model, data, target, q_seed=Q_SEED, iters=300, tol=1e-6):
    """刃先が target、挿入方向がワールド +x を向く関節角を減衰最小二乗で求める。"""
    sid = model.site("tip").id
    lo, hi = model.jnt_range[:7].T
    q = q_seed.copy()
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    err = np.full(6, np.inf)
    for _ in range(iters):
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        R = data.site_xmat[sid].reshape(3, 3)
        err = np.r_[target - data.site_xpos[sid], rot_error(R, np.eye(3))]
        if np.abs(err).max() < tol:
            break
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        J = np.vstack([jp, jr])[:, :7]
        JJt = J @ J.T + 1e-6 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err)
        # 余った 1 自由度は基準姿勢へ寄せる
        N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
        dq += N @ (0.1 * (q_seed - q))
        q = np.clip(q + np.clip(dq, -0.2, 0.2), lo + 0.02, hi - 0.02)
    return q, np.abs(err).max()


def pose_bank(model, center, spread, n, seed=0):
    """構える位置を center ± spread で散らした n 個の姿勢。最初の 1 個は中心。"""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    center, spread = np.asarray(center, float), np.asarray(spread, float)
    out, q_c = [], None
    for i in range(n):
        t = center + (0 if i == 0 else 1) * rng.uniform(-1, 1, 3) * spread
        q, e = solve_ik(model, data, t, Q_SEED if q_c is None else q_c)
        if e > 1e-4:
            raise RuntimeError(f"IK が収束しない: target={t}, err={e:.2e}")
        q_c = q if q_c is None else q_c
        out.append(q)
    return np.array(out)
