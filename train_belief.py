"""比較用: 動きは人が決め (傾けて左右になぞる)、穴の位置の推定だけを教師あり学習する。

例: python train_belief.py --sim warp --envs 4096 --iters 150 --out runs/belief
"""

import argparse
import json
import time
from pathlib import Path

import torch

from blackout_plug.baseline import SweepSearch
from blackout_plug.build import make_env
from blackout_plug.nets import Agent, BeliefGrid
from blackout_plug.ppo import evaluate


def fit(env, out, iters, horizon=32, epochs=2, chunks=4, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    agent, grid = Agent().to(env.dev), BeliefGrid(device=env.dev)
    ctl = SweepSearch(env, agent)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    env.reset_all()
    env.stagger()
    log, t0 = [], time.time()
    for it in range(1, iters + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, 1.5 * (1 - (it - 1) / iters) + 0.05)
        h0, O, Y, D, st = ctl.h.clone(), [], [], [], []
        for _ in range(horizon):
            obs = env.observe()
            a = ctl.act(obs)
            O.append(obs)
            Y.append(env.offset.clone())
            _, done, info = env.step(a)
            D.append(done)
            idx = done.nonzero().squeeze(-1)
            if len(idx):
                st.append(torch.stack([info["success"][idx].float(), info["time"][idx].float()], -1))
                env.reset(idx)
                ctl.reset(idx)
        O, Y, D = torch.stack(O), torch.stack(Y), torch.stack(D)
        tot = 0.0
        for _ in range(epochs):
            for mb in torch.randperm(env.n, device=env.dev).chunk(chunks):
                h, ls = h0[mb], []
                for t in range(horizon):
                    h, logit = agent.remember(O[t, mb], h)
                    ls.append(logit)
                    h = h * (~D[t, mb])[:, None]
                loss = -(grid.target(Y[:, mb]) * torch.stack(ls).log_softmax(-1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach()) / (epochs * chunks)
        s = torch.cat(st).mean(0).tolist() if st else [float("nan")] * 2
        log.append(dict(it=it, steps=it * horizon * env.n, min=round((time.time() - t0) / 60, 2), succ=round(s[0], 3),
                        time=round(s[1], 2), bel=round(tot, 4)))
        if it % 10 == 0 or it <= 2:
            print(" ".join(f"{k}={v}" for k, v in log[-1].items()), flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(agent=agent.state_dict(), net=dict(hidden=agent.hidden)), out / "last.pt")
    (out / "log.json").write_text(json.dumps(log))
    return agent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=["warp", "cpu"], default="warp")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--eval", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/belief")
    a = ap.parse_args()
    env = make_env(a.sim, a.envs, seed=a.seed)
    agent = fit(env, a.out, a.iters, seed=a.seed)
    for name, ctl in (("sweep (no AI)", SweepSearch(env)), ("sweep + belief", SweepSearch(env, agent))):
        for off in (0.004, 0.008, 0.012):
            r = evaluate(env, ctl, a.eval, off)
            r.pop("rows")
            print(f"eval {name} ±{off * 1e3:.0f} mm:", json.dumps(r), flush=True)
