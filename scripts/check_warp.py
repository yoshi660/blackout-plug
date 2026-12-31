"""GPU 版 (MuJoCo Warp) が CPU 版 (MuJoCo) と同じ物理になっているかの確認と、速度の計測。

確認には「プラグを傾けて壁をなぞり、穴に引っかかるか」を使う。
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blackout_plug.build import make_env  # noqa: E402
from blackout_plug.env import EnvConfig  # noqa: E402

QUIET = dict(noise_f=0, noise_t=0, bias_f=0, bias_t=0, tilt_max=0, roll_max=0, dist_err=0, max_steps=4000,
             range_max=0.05, decim=10)


def sweep(kind: str, pitches=(0.0, 12.0, -12.0), dz=np.arange(-6, 7)):
    """高さが dz mm ずれた穴の上を、左右になぞる。戻り値は各条件の刃先の軌跡 [mm]。"""
    cfg = EnvConfig(**QUIET)
    n = len(pitches) * len(dz)
    env = make_env(kind, n, cfg=cfg, poses=1)
    off = torch.tensor([[8e-3, z * 1e-3] for _ in pitches for z in dz], dtype=torch.float32)
    env.reset(torch.arange(n, device=env.dev), offset=off, friction=torch.full((n,), 0.3))
    goal = torch.tensor(np.deg2rad(np.repeat(pitches, len(dz))), dtype=torch.float32, device=env.dev)
    dt, (lo, hi) = cfg.decim * env.sim.dt, cfg.f_range
    a, traj = torch.zeros(n, 5, device=env.dev), []
    for k in range(int(1.3 / dt) + int(0.018 / 0.03 / dt)):
        t = k * dt
        a[:, 2] = 2 * ((3.0 if t < 1.2 else 6.0) - lo) / (hi - lo) - 1
        a[:, 4] = ((goal - env.rot_des[:, 1]) / dt / cfg.rot_rate[1]).clamp(-1, 1)
        a[:, 0] = 0 if t < 1.3 else 0.03 / cfg.v_max
        env.step(a)
        traj.append(env.tip_in_outlet() * 1e3)
    return torch.stack(traj).cpu().numpy().reshape(-1, len(pitches), len(dz), 3)


def show(name, tr, pitches=(0, 12, -12)):
    for i, p in enumerate(pitches):
        print(f"  {name:4s} 傾き{p:+3d}度  引っかかり: " + "".join("o" if abs(y) < 1.5 else "." for y in tr[-1, i, :, 1]))


if __name__ == "__main__":
    c = sweep("cpu")
    show("CPU", c)
    if "--cpu-only" in sys.argv:
        sys.exit()
    g = sweep("warp")
    show("GPU", g)
    same = (np.abs(c[-1, ..., 1]) < 1.5) == (np.abs(g[-1, ..., 1]) < 1.5)
    k = int(1.2 / 0.02)
    print(f"  引っかかりの一致 {same.sum()}/{same.size}, 接触直後の刃先位置の差 最大 {np.abs(c[k] - g[k]).max():.3f} mm, "
          f"最後の差の中央値 {np.median(np.abs(c[-1] - g[-1])):.3f} mm", flush=True)
    for n in (1024, 2048, 4096, 8192):
        env = make_env("warp", n, poses=16)
        a = torch.rand(n, 5, device=env.dev) * 2 - 1
        for _ in range(4):
            env.step(a)
        torch.cuda.synchronize()
        t, m = time.time(), 20
        for _ in range(m):
            env.step(torch.rand(n, 5, device=env.dev) * 2 - 1)
        torch.cuda.synchronize()
        el = time.time() - t
        d = env.sim.d
        print(f"  {n:5d} 環境: {m * n / el:8.0f} 判断/秒 ({m * n * 25 / el / 1e6:.2f} M 物理ステップ/秒), "
              f"接触 {d.nacon.numpy()[0]}, 容量超過 {int((d.overflow.numpy() != 0).sum())} 環境, "
              f"GPU メモリ {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB 空き", flush=True)
        del env
