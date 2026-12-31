"""4 つの方式を同じ条件で比べ、条件を厳しくしたときの成功率も測る (GPU 用)。

例: python scripts/compare.py --policy runs/main/last.pt --belief runs/belief/last.pt --out runs/compare
結果: summary.json (各条件の成功率など) と times.npz (成功までの時間と穴の位置。グラフ用)
"""

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blackout_plug.baseline import SpiralSearch, SweepSearch  # noqa: E402
from blackout_plug.build import make_env  # noqa: E402
from blackout_plug.env import EnvConfig  # noqa: E402
from blackout_plug.nets import load_agent  # noqa: E402
from blackout_plug.ppo import PolicyActor, evaluate  # noqa: E402
from blackout_plug.scene import SceneConfig  # noqa: E402


class SpiralActor(SpiralSearch):
    def __call__(self, obs):
        return self.act()


METHODS = ("spiral", "sweep", "sweep_ai", "policy")
# らせん探索の設定を変えた確認 (標準は 速さ 30 mm/s, 間隔 0.8 mm, 押す力 5 N)。比較相手だけが不利な設定になっていないかを見る
TUNE = {"speed=20": dict(speed=0.02), "speed=40": dict(speed=0.04), "pitch=0.5": dict(pitch=0.5e-3), "pitch=1.2": dict(pitch=1.2e-3),
        "push=3": dict(push=3.0), "push=8": dict(push=8.0), "speed=40,pitch=1.2": dict(speed=0.04, pitch=1.2e-3), "speed=40,push=8": dict(speed=0.04, push=8.0)}


def conditions():
    """(名前, 値, 制限時間, シーンの変更, 環境の変更, 穴のずれ)。学習時は ずれ±12, 摩擦 0.15〜0.45, 傾き±1.5度, すき間 0.8 mm。"""
    for off in (4, 8, 12):
        yield "offset", off, 30, {}, {}, off
    yield "limit10", 12, 10, {}, {}, 12
    for mu in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
        yield "friction", mu, 10, {}, dict(friction=(mu, mu)), 12
    for deg in (0.0, 1.5, 3.0, 4.5, 6.0):
        yield "tilt", deg, 10, {}, dict(tilt_max=float(np.deg2rad(deg))), 12
    for c in (0.4, 0.6, 0.8, 1.2):
        yield "clearance", c, 10, dict(clear_t=c * 1e-3, clear_w=(c + 0.2) * 1e-3), {}, 12
    for key in TUNE:
        yield "spiral_tune", key, 30, {}, {}, 12
    for lead in (5, 7, 10):  # 摩擦 0.8 で失敗する原因の確認: 横に動かす力の上限 (1200 N/m x lead) を変える
        yield "lead", lead, 10, {}, dict(friction=(0.8, 0.8), lead_max=lead * 1e-3), 12


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="runs/main/last.pt")
    ap.add_argument("--belief", default="runs/belief/last.pt")
    ap.add_argument("--sim", default="warp")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default="runs/compare")
    a = ap.parse_args()
    out, rows, times, t0 = Path(a.out), [], {}, time.time()
    out.mkdir(parents=True, exist_ok=True)
    if a.only and (out / "summary.json").exists():  # 一部だけ測るときは、ほかの条件の結果を残す
        rows = [r for r in json.loads((out / "summary.json").read_text()) if r["cond"] not in a.only]
        times = {k: v for k, v in np.load(out / "times.npz").items() if k.split("|")[0] not in a.only}
    for name, val, limit, sc, ec, off in conditions():
        if a.only and name not in a.only:
            continue
        for method in {"spiral_tune": ("spiral",), "lead": ("policy",)}.get(name, METHODS):
            path = {"policy": a.policy, "sweep_ai": a.belief}.get(method)
            if path and not Path(path).exists():
                continue
            cfg = replace(EnvConfig(), max_steps=limit * 20, range_max=0.024 if method == "policy" else 0.05, **ec)
            env = make_env(a.sim, a.envs, replace(SceneConfig(), **sc), cfg, seed=11)
            agent = load_agent(path, env.dev)[0] if path else None
            actor = {"spiral": lambda: SpiralActor(env, **TUNE.get(val, {})), "sweep": lambda: SweepSearch(env),
                     "sweep_ai": lambda: SweepSearch(env, agent), "policy": lambda: PolicyActor(env, agent)}[method]()
            r = evaluate(env, actor, a.envs, off * 1e-3)
            x = r.pop("rows").numpy()
            times[f"{name}|{val}|{method}"] = np.where(x[:, 0] > 0, x[:, 1], np.nan).astype(np.float32)
            if name in ("offset", "limit10"):
                times[f"{name}|{val}|{method}|hole"] = (x[:, 4:6] * 1e3).astype(np.float32)
            rows.append(dict(cond=name, value=val, limit=limit, method=method, **r))
            print(f"[{(time.time() - t0) / 60:.1f} min] {name}={val} limit={limit}s {method}:", json.dumps(r), flush=True)
            del env, actor, agent
            gc.collect()
        (out / "summary.json").write_text(json.dumps(rows, indent=1))
        np.savez_compressed(out / "times.npz", **times)
