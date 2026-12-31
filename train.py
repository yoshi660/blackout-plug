"""学習の入口。Colab (GPU) では --sim warp、手元の動作確認では --sim cpu を使う。

例: python train.py --sim warp --envs 2048 --iters 400 --out runs/main
"""

import argparse
import json
from dataclasses import replace

import torch

from blackout_plug.build import ProcEnv, make_env
from blackout_plug.env import EnvConfig
from blackout_plug.ppo import PolicyActor, PPOConfig, Trainer, evaluate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=["warp", "cpu"], default="warp")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--offset-start", type=float, default=3e-3)
    ap.add_argument("--eval", type=int, default=0, help="学習後に試す回数")
    ap.add_argument("--resume")
    ap.add_argument("--no-tilt", action="store_true", help="比較実験: プラグを傾ける動きを使わせない")
    ap.add_argument("--no-belief", action="store_true", help="比較実験: 穴の位置の推定マップを使わせない")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6, help="--sim cpu のときの並列プロセス数")
    ap.add_argument("--out", default="runs/main")
    a = ap.parse_args()

    if a.sim == "cpu":
        torch.set_num_threads(6)
    cfg = replace(EnvConfig(), rot_lim=(0.15, 0.0)) if a.no_tilt else EnvConfig()
    env = ProcEnv(a.envs, a.workers, cfg=cfg, seed=a.seed) if a.sim == "cpu" else make_env("warp", a.envs, cfg=cfg, seed=a.seed)
    tr = Trainer(env, PPOConfig(iters=a.iters, horizon=a.horizon, max_minutes=a.minutes, offset_start=a.offset_start),
                 a.out, a.seed, use_belief=not a.no_belief)
    if a.resume:
        tr.resume(a.resume)
    agent = tr.train()
    if a.eval:
        for off in (0.004, 0.008, 0.012):
            r = evaluate(env, PolicyActor(env, agent), a.eval, off)
            r.pop("rows")
            print("eval offset ±%.0f mm:" % (off * 1e3), json.dumps(r), flush=True)
