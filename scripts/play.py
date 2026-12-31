"""学習した AI を、MuJoCo の画面の中で続けて動かす。提出した動画は、これを実行した画面の録画。

  python scripts/play.py                        # 10 回続けて挿す (Ctrl+C で終わる)
  python scripts/play.py --trials 3 --seed 5

1 回の流れ
  1. コンセントの位置・壁までの距離・摩擦などを選び直す (部屋は停電中)
  2. 構えの位置まで近づく            … 決まった動き
  3. 手首の力だけで穴を探し、挿す    … AI
  4. 挿さるとランプが点く。抜いて離れる … 決まった動き

窓は、部屋全体と手元の拡大の 2 つ。人が見るためのもので、AI には渡していない。
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blackout_plug.build import make_env  # noqa: E402
from blackout_plug.film import Stage  # noqa: E402
from blackout_plug.nets import load_agent  # noqa: E402
from blackout_plug.poses import solve_ik  # noqa: E402
from blackout_plug.ppo import PolicyActor  # noqa: E402

BACK = np.array([-0.20, 0.10, 0.12])  # 構えの位置から見た、離れて待つ位置 [m]
KP, KD = torch.tensor([600, 600, 600, 600, 250, 150, 50.0]), torch.tensor([50, 50, 50, 50, 20, 15, 10.0])


def glow(t):
    """ランプの明るさ。点いた瞬間に少しちらつく (t は通電からの秒数)。"""
    for t0, g in ((0.05, 0.75), (0.11, 0.08), (0.17, 0.85), (0.23, 0.35)):
        if t < t0:
            return g
    return min(1.0, 0.8 + (t - 0.23))


class Screen:
    """シミュレーションの状態を 2 つの窓に写し、実際の時間に合わせて進める。動きには影響しない。"""

    EVERY = 12  # 物理 12 ステップ (24 ms) ごとに描き直す

    def __init__(self, env):
        self.env, self.k, self.on, self.g, self.late, self.lamp = env, 0, None, 0.0, [], []
        self.views = []
        for name, mode, cam, fovy in (("room", "room", ((0.25, -0.50, 0.42), 1.55, 40, -17), 45),
                                      ("closeup", "show", (None, 0.62, 40, -52), 12)):
            s = Stage(name=name)
            s.m.vis.global_.fovy, s.m.vis.quality.shadowsize, s.m.mat_reflectance[:] = fovy, 2048, 0  # 普通の PC でも滑らかに動く軽さにする
            self._pose(s, mode)
            v = mujoco.viewer.launch_passive(s.m, s.d, show_left_ui=False, show_right_ui=False)
            with v.lock():
                v.cam.distance, v.cam.azimuth, v.cam.elevation = cam[1:]
                v.cam.lookat[:] = self._look() if cam[0] is None else cam[0]
                v.opt.sitegroup[:] = 0
                v.opt.geomgroup[:] = 1
                v.opt.geomgroup[3] = 0  # 接触の計算用の形
                v.opt.geomgroup[4] = v.opt.geomgroup[5] = mode == "room"  # 床と机、腕の根元
            self.views.append((s, v, mode, cam[0] is None))
        self.raw, env.sim.step = env.sim.step, self.step

    def start(self, wait):
        """窓を並べたり録画を始めたりする時間をおいてから、時計を動かし始める。"""
        time.sleep(wait)
        self.t0 = time.perf_counter()

    def _look(self):
        return self.env.nominal[0].numpy() + np.array([-0.012, 0, 0])

    def _pose(self, s, mode):
        e = self.env
        s.pose(e.sim.qpos[0].numpy(), dict(out_pos=e.out_pos[0].numpy(), out_mat=e.out_mat[0].numpy(), nominal=e.nominal[0].numpy()))
        s._light(mode, self.g)

    def step(self):
        self.raw()
        self.k += 1
        if self.k % self.EVERY:
            return
        depth = float(self.env.tip_in_outlet()[0, 0])  # 刃が奥まで入ると通電し、抜けると消える
        if self.on is None and depth > self.env.cfg.success_depth:
            self.on = self.k
            self.lamp.append(time.time())
        elif self.on is not None and depth < 0.010:
            self.on = None
            self.lamp.append(time.time())
        old, self.g = self.g, 0.0 if self.on is None else glow((self.k - self.on) * self.env.sim.dt)
        for s, v, mode, follow in self.views:
            if not v.is_running():
                raise KeyboardInterrupt
            with v.lock():
                self._pose(s, mode)
                if follow:
                    v.cam.lookat[:] += 0.06 * (self._look() - v.cam.lookat)
                else:
                    v.user_scn.ngeom = 0
                    s.cord(v.user_scn, n=30)
            v.sync(state_only=mode != "room" or old == self.g)  # モデル全体を写すのは、部屋の明かりが変わったときだけ
        late = time.perf_counter() - self.t0 - self.k * self.env.sim.dt
        if late < 0:
            time.sleep(-late)
        elif late > 0.05:  # 計算が追いつかないときは、早送りで取り戻さずに、その分だけ遅らせる
            self.t0 += late
            self.late.append((self.k * self.env.sim.dt, late))


def move(env, q1, seconds, settle=0.0):
    """関節の PD 制御で、いまの姿勢から q1 までなめらかに動く。"""
    q0, n = env.sim.qpos[0].clone(), int(seconds / env.sim.dt)
    for k in range(n + int(settle / env.sim.dt)):
        s = min(1.0, k / n)
        ref = q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        env.sim.ctrl[0] = env.sim.bias[0] + KP * (ref - env.sim.qpos[0]) - KD * env.sim.qvel[0]
        env.sim.step()


def push(env, force, seconds):
    """傾きを戻してまっすぐ押す (force が負なら引き抜く)。"""
    c = env.cfg
    dt, (lo, hi) = c.decim * env.sim.dt, c.f_range
    for _ in range(int(seconds / dt)):
        a = torch.zeros(1, 5)
        a[:, 2] = 2 * (force - lo) / (hi - lo) - 1
        a[:, 3:] = (-env.rot_des / dt / torch.tensor(c.rot_rate)).clamp(-1, 1)
        env.step(a)


def next_outlet(env):
    """コンセントの位置などを選び直す。ロボットの姿勢はそのままにし、次の構えの関節角を返す。"""
    d = env.sim.datas[0]
    q, v = d.qpos.copy(), d.qvel.copy()
    env.reset(torch.arange(1))
    d.qpos[:], d.qvel[:] = q, v
    mujoco.mj_forward(env.sim.models[0], d)
    env.sim._read(0)
    return env.bank["q"][env.b[0]]


def back_pose(env, q):
    """構えの姿勢 q から、BACK だけ離れた位置の関節角。"""
    m = env.sim.model
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    return torch.as_tensor(solve_ik(m, d, d.site("tip").xpos + BACK, q_seed=np.asarray(q, float))[0], dtype=torch.float32)


def search(env, actor):
    """AI に任せて、挿さるか時間切れになるまで動かす。0.5 秒ごとに、感じている力と推定した穴の位置を表示する。"""
    actor.reset(torch.arange(1))
    obs = env.observe()
    for k in range(1, env.cfg.max_steps + 1):
        _, done, info = env.step(actor(obs))
        if k % 10 == 0 or done[0]:
            f, e = env.wrench[0].mean(0), actor.p.estimate[0] * 1e3
            print(f" {k * 0.05:4.1f} 秒 | 力 {f.norm():4.1f} N | 穴の推定 {e[0]:+5.1f}, {e[1]:+5.1f} mm", flush=True)
        if done[0]:
            break
        obs = env.observe()
    return bool(info["success"][0]), float(info["time"][0]), float(info["peak"][0])


@torch.no_grad()
def main(a):
    torch.set_num_threads(1)
    env = make_env("cpu", 1, seed=a.seed)
    actor = PolicyActor(env, load_agent(a.ckpt)[0])
    print(f"学習した AI: {a.ckpt}\n穴のずれ: 左右・上下に最大 ±{env.cfg.offset_max * 1e3:.0f} mm (毎回ランダム)\n", flush=True)
    q = next_outlet(env)
    env.sim.reset(torch.arange(1), dict(env.bank, q=back_pose(env, q)[None]), torch.zeros(1, dtype=torch.long), env.out_pos, env.out_mat.new_tensor([[1.0, 0, 0, 0]]), env.mu)
    screen, log = Screen(env), []
    screen.start(a.wait)
    try:
        move(env, back_pose(env, q), 1.0)
        for i in range(a.trials):
            if i:
                q = next_outlet(env)
                move(env, back_pose(env, q), 1.4)
            move(env, q, 1.6, settle=0.3)
            y, z = env.offset[0] * 1e3
            print(f"[{i + 1}/{a.trials}] 探索開始", flush=True)
            ok, sec, peak = search(env, actor)
            log.append((ok, sec, peak))
            print(f" {'挿入成功' if ok else '時間切れ'} {sec:5.2f} 秒   | 穴の正解 {y:+5.1f}, {z:+5.1f} mm\n", flush=True)
            push(env, 8.0, a.hold)
            push(env, -4.0, 1.3)
        ok, sec, peak = np.array(log).T
        print(f"{len(log)} 回中 {int(ok.sum())} 回 成功\n中央値: 時間 {np.median(sec[ok > 0]) if ok.any() else np.nan:.1f} 秒, 最大の力 {np.median(peak):.0f} N", flush=True)
        move(env, back_pose(env, q), 1.4, settle=a.tail)
    except KeyboardInterrupt:
        print("終わります")
    if a.verbose:
        print(f"シミュレーション {screen.k * env.sim.dt:.1f} 秒, 遅れの合計 {sum(x for _, x in screen.late):.2f} 秒", [(round(t, 1), round(x, 2)) for t, x in screen.late], "\nランプの点灯・消灯の時刻", [round(t, 2) for t in screen.lamp], file=sys.stderr)
    for _, v, *_ in screen.views:
        v.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/last.pt")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wait", type=float, default=6.0, help="窓を開いてから動き始めるまでの秒数")
    ap.add_argument("--hold", type=float, default=1.6, help="挿したあと、そのまま待つ秒数")
    ap.add_argument("--tail", type=float, default=1.0, help="最後に、離れた位置で待つ秒数")
    ap.add_argument("--verbose", action="store_true", help="実際の時間からの遅れも、最後に標準エラーへ出す")
    main(ap.parse_args())
