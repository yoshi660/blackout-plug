"""環境を組み立てる関数と、CPU の複数プロセスで環境を並列に進める仕組み。"""

from __future__ import annotations

import mujoco
import torch
import torch.multiprocessing as mp

from .env import ACT_DIM, OBS_DIM, PRIV_DIM, EnvConfig, PlugEnv
from .poses import HOME_TIP, pose_bank
from .scene import SceneConfig, build_xml
from .sim import CpuSim, WarpSim, make_bank


def make_env(kind: str, n: int, scene=SceneConfig(), cfg=EnvConfig(), seed=0, poses=64):
    """kind="warp" は GPU、"cpu" は通常の MuJoCo。構える位置は ±3 cm 散らす。"""
    xml = build_xml(scene)
    sim = WarpSim(xml, n) if kind == "warp" else CpuSim(xml, n)
    m = mujoco.MjModel.from_xml_string(xml)
    bank = make_bank(xml, pose_bank(m, HOME_TIP, [0.0, 0.03, 0.03], poses), sim.device)
    return PlugEnv(sim, bank, cfg, seed)


def _worker(rank, n, seed, scene, cfg, conn, sh):
    torch.set_num_threads(1)
    env = make_env("cpu", n, scene, cfg, seed * 1000 + rank, poses=16)
    me = slice(rank * n, (rank + 1) * n)

    def publish():
        for k, v in (("obs", env.observe()), ("priv", env.privileged()), ("offset", env.offset), ("yz", env.tip_yz())):
            sh[k][me] = v

    while True:
        cmd, offset_now = conn.recv()
        env.offset_now = offset_now
        if cmd == "step":
            rew, done, info = env.step(sh["act"][me])
            sh["rew"][me], sh["done"][me] = rew, done
            for k in ("success", "bad", "out", "time", "peak"):
                sh[k][me] = info[k]
            sh["ep_offset"][me] = info["offset"]
            env.reset(done.nonzero().squeeze(-1))
        elif cmd == "reset":
            env.reset_all()
        elif cmd == "stagger":
            env.stagger()
        publish()
        conn.send(True)


class ProcEnv:
    """PlugEnv と同じ使い方ができる並列版。終わった環境は自動でリセットされる。"""

    dev = torch.device("cpu")

    def __init__(self, n: int, workers: int, scene=SceneConfig(), cfg=EnvConfig(), seed=0):
        per = n // workers
        self.n, self.cfg, self.offset_now = per * workers, cfg, cfg.offset_max
        f = lambda *s: torch.zeros(self.n, *s).share_memory_()
        b = lambda: torch.zeros(self.n, dtype=torch.bool).share_memory_()
        self.sh = dict(obs=f(OBS_DIM), priv=f(PRIV_DIM), act=f(ACT_DIM), yz=f(2), offset=f(2), ep_offset=f(2),
                       rew=f(), time=f(), peak=f(), done=b(), success=b(), bad=b(), out=b())
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for r in range(workers):
            here, there = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(r, per, seed, scene, cfg, there, self.sh), daemon=True)
            p.start()
            self.conns.append(here)
            self.procs.append(p)

    def _call(self, cmd):
        for c in self.conns:
            c.send((cmd, self.offset_now))
        for c in self.conns:
            c.recv()

    def reset_all(self):
        self._call("reset")
        return self.observe()

    def stagger(self):
        self._call("stagger")

    def reset(self, idx):
        pass  # 子プロセス側で済んでいる

    def observe(self):
        return self.sh["obs"].clone()

    def privileged(self):
        return self.sh["priv"].clone()

    def tip_yz(self):
        return self.sh["yz"].clone()

    @property
    def offset(self):
        return self.sh["offset"].clone()

    def step(self, act):
        s = self.sh
        s["act"].copy_(act)
        self._call("step")
        info = {k: s[k].clone() for k in ("success", "bad", "out", "time", "peak")}
        info["offset"] = s["ep_offset"].clone()
        return s["rew"].clone(), s["done"].clone(), info
