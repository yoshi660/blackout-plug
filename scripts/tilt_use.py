"""学習した AI が、傾きをどう使っているかを調べる。

傾きの指令と実際の傾きを、挿さった深さごとに記録する。
さらに、傾きを戻す動きだけを禁止して、挿せなくなるかを比べる (穴の位置などの条件は同じ)。

  python scripts/tilt_use.py --out docs/figures/tilt_use.json
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blackout_plug.build import make_env  # noqa: E402
from blackout_plug.nets import load_agent  # noqa: E402
from blackout_plug.ppo import PolicyActor  # noqa: E402

DEPTHS = (1.0, 4.0, 8.0, 12.0)  # [mm]


@torch.no_grad()
def trial(job):
    ckpt, keep, n, seed = job
    torch.set_num_threads(1)
    env = make_env("cpu", n, seed=seed, poses=16)
    actor = PolicyActor(env, load_agent(ckpt)[0])
    env.offset_now = 0.012
    obs = env.reset_all()
    actor.reset(torch.arange(n))
    live, log, out = torch.ones(n, dtype=torch.bool), [[] for _ in range(n)], []
    while live.any():
        a = actor(obs).clone()
        if keep:
            a[:, 4] = a[:, 4].clamp(min=0)  # 傾きを増やすことはできるが、戻せない
        _, done, info = env.step(a)
        ax = torch.einsum("nji,nj->ni", env.out_mat, env.sim.tip_mat[:, :, 0])  # プラグの向き (コンセントから見た)
        real, cmd = torch.rad2deg(-torch.atan2(ax[:, 2], ax[:, 0])), torch.rad2deg(env.rot_des[:, 1])
        for i in live.nonzero().flatten().tolist():
            log[i].append((float(info["depth"][i]) * 1e3, float(cmd[i]), float(real[i])))
            if done[i]:
                out.append(dict(ok=bool(info["success"][i]), time=float(info["time"][i]), peak=float(info["peak"][i]), log=log[i]))
                live[i] = False
        obs = env.observe()
    return out


def summary(runs):
    ok = [r for r in runs if r["ok"]]
    q = lambda x: [round(float(v), 1) for v in np.quantile(x, (0.05, 0.5, 0.95))]
    s = dict(n=len(runs), success=round(len(ok) / len(runs), 3))
    if not ok:
        return s
    s |= dict(time=q([r["time"] for r in ok]), peak=q([r["peak"] for r in ok]))
    L = [np.array(r["log"]) for r in ok]
    s["slide"] = dict(cmd=q(np.concatenate([x[(x[:, 0] > -0.5) & (x[:, 0] < 0.5), 1] for x in L])), real=q(np.concatenate([x[(x[:, 0] > -0.5) & (x[:, 0] < 0.5), 2] for x in L])))
    for d in DEPTHS:  # その深さを最後に通ったとき
        r = np.array([x[len(x) - np.argmax(x[::-1, 0] < d) - 1 + 1] if (x[:, 0] < d).any() and x[-1, 0] >= d else x[-1] for x in L])
        s[f"{d:g}mm"] = dict(cmd=q(r[:, 1]), real=q(r[:, 2]))
    end = np.array([x[-1] for x in L])
    s["end"] = dict(cmd=q(end[:, 1]), real=q(end[:, 2]))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/last.pt")
    ap.add_argument("--workers", type=int, default=4, help="条件ごとの並列数。1 つにつき 16 回試す")
    ap.add_argument("--seed", type=int, default=70)
    ap.add_argument("--out")
    a = ap.parse_args()
    jobs = [(a.ckpt, keep, 16, a.seed + i) for keep in (False, True) for i in range(a.workers)]
    with ProcessPoolExecutor(len(jobs)) as ex:
        r = list(ex.map(trial, jobs))
    w = a.workers
    res = dict(normal=summary(sum(r[:w], [])), keep=summary(sum(r[w:], [])))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
