"""通常の MuJoCo (CPU) で各方式を同じ条件で試し、成功率・時間・接触力を比べる。

例: python scripts/evaluate.py --method policy --ckpt runs/main/last.pt --offset 12 --episodes 480
    python scripts/evaluate.py --method spiral --offset 12 --limit 60
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blackout_plug.baseline import SpiralSearch, SweepSearch  # noqa: E402
from blackout_plug.build import make_env  # noqa: E402
from blackout_plug.env import EnvConfig  # noqa: E402
from blackout_plug.nets import load_agent  # noqa: E402
from blackout_plug.ppo import PolicyActor, evaluate  # noqa: E402
from blackout_plug.scene import SceneConfig  # noqa: E402


class SpiralActor:
    def __init__(self, env):
        self.b = SpiralSearch(env)

    def __call__(self, obs):
        return self.b.act()

    def reset(self, idx):
        self.b.reset(idx)


def trial(job):
    method, ckpt, offset, n, episodes, seed, limit, scene, over = job
    torch.set_num_threads(1)
    cfg = replace(EnvConfig(), max_steps=int(limit * 20), **over)
    if method != "policy":
        cfg = replace(cfg, range_max=0.05)  # 決まった動きは範囲外へ出ても打ち切らない
    env = make_env("cpu", n, scene, cfg, seed, poses=16)
    actor = {"spiral": lambda: SpiralActor(env), "sweep": lambda: SweepSearch(env),
             "sweep_ai": lambda: SweepSearch(env, load_agent(ckpt)[0]), "policy": lambda: PolicyActor(env, load_agent(ckpt)[0])}[method]()
    return evaluate(env, actor, episodes, offset)["rows"].numpy()


def run(method, ckpt, offset_mm, episodes, limit=10.0, workers=6, seed=7, scene=SceneConfig(), over=None):
    per = episodes // workers
    jobs = [(method, ckpt, offset_mm * 1e-3, 16, per, seed + i, limit, scene, over or {}) for i in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        r = np.concatenate(list(ex.map(trial, jobs)))
    ok, q = r[:, 0] > 0, lambda x, p: round(float(np.quantile(x, p)), 2) if len(x) else None
    p, n = ok.mean(), len(r)
    return dict(method=method, offset_mm=offset_mm, limit_s=limit, n=n, success=round(float(p), 3),
                ci95=round(float(1.96 * np.sqrt(p * (1 - p) / n)), 3), time_median=q(r[ok, 1], 0.5),
                time_p90=q(r[ok, 1], 0.9), peak_median=q(r[:, 2], 0.5), peak_p95=q(r[:, 2], 0.95)), r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["spiral", "sweep", "sweep_ai", "policy"], required=True)
    ap.add_argument("--ckpt", default="runs/main/last.pt")
    ap.add_argument("--offset", type=float, nargs="+", default=[12.0])
    ap.add_argument("--episodes", type=int, default=480)
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = []
    for off in a.offset:
        s, _ = run(a.method, a.ckpt, off, a.episodes, a.limit, a.workers)
        res.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
