"""試行の記録と、停電した部屋のセット (見た目だけ)。実行画面 (scripts/play.py) と図で使う。

試行は、学習・評価と同じ環境でシミュレーションする。部屋のセットは、その関節角を受け取って描くだけなので、
動きは評価のときとまったく同じになる。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from .env import EnvConfig
from .scene import SceneConfig, build_xml

PROTRUDE = 0.008  # 壁からプレートが出っ張る量 [m]
LAMP = np.array([0.33, -1.02, 0.42])  # ランプの台座の位置


# ---- 記録 ------------------------------------------------------------------------
@torch.no_grad()
def record(env, actor, offsets, friction=None, hold=1.2):
    """offsets [m] の各条件を並列に試し、試行ごとの記録 (dict) のリストを返す。"""
    n, c, dev = env.n, env.cfg, env.dev
    dt = c.decim * env.sim.dt
    mu = None if friction is None else torch.full((n,), float(friction))
    env.reset(torch.arange(n, device=dev), offset=torch.as_tensor(offsets, dtype=torch.float32), friction=mu)
    if hasattr(actor, "reset"):
        actor.reset(torch.arange(n, device=dev))
    q, w, tip, dep = [env.sim.qpos.clone()], [], [env.tip_yz().clone()], [env.tip_in_outlet()[:, 0].clone()]
    belief, est, mem, act = [], [], [], []
    raw = env.sim.step

    def logged():
        raw()
        q.append(env.sim.qpos.clone())
        tip.append(env.tip_yz().clone())
        dep.append(env.tip_in_outlet()[:, 0].clone())
        w.append((env.sim.sensor - env.weight)[:, :3].clone())

    env.sim.step = logged
    end, ok = torch.full((n,), -1), torch.zeros(n, dtype=torch.bool)
    obs, extra = env.observe(), int(hold / dt)
    rate, (lo, hi) = torch.tensor(c.rot_rate, device=dev), c.f_range
    for t in range(c.max_steps + extra):
        a = actor(obs)
        pol = getattr(actor, "p", None)
        if pol is not None:
            belief.append(pol.logits.softmax(-1).clone())
            est.append(pol.estimate.clone())
            mem.append(pol.h.clone())
            act.append(a.clamp(-1, 1).clone())
        # 挿さった後は、まっすぐに戻しながら軽く押さえて待つ
        rest = torch.zeros_like(a)
        rest[:, 2] = 2 * (8.0 - lo) / (hi - lo) - 1
        rest[:, 3:] = (-env.rot_des / dt / rate).clamp(-1, 1)
        a = torch.where((end >= 0)[:, None].to(dev), rest, a)
        _, done, info = env.step(a)
        new = done.cpu() & (end < 0)
        end[new], ok[new] = t + 1, info["success"].cpu()[new]
        if (end >= 0).all() and t + 1 >= int(end.max()) + extra:
            break
        obs = env.observe()
    env.sim.step = raw
    q, w, tip, dep = (torch.stack(x).cpu().numpy() for x in (q, w, tip, dep))
    belief = torch.stack(belief).cpu().numpy() if belief else None
    est, mem, act = (torch.stack(x).cpu().numpy() if x else None for x in (est, mem, act))
    out = []
    for i in range(n):
        e = int(end[i])
        k = (e + extra) * c.decim
        d = dict(q=q[: k + 1, i], w=w[:k, i], tip=tip[: k + 1, i], depth=dep[: k + 1, i], end=e, ok=bool(ok[i]), dt=env.sim.dt, decim=c.decim,
                 offset=env.offset[i].cpu().numpy(), nominal=env.nominal[i].cpu().numpy(),
                 out_pos=env.out_pos[i].cpu().numpy(), out_mat=env.out_mat[i].cpu().numpy(), mu=float(env.mu[i]))
        if belief is not None:
            d.update(belief=belief[: e + extra, i].astype(np.float32), est=est[: e + extra, i], mem=mem[: e + extra, i], act=act[: e + extra, i])
        out.append(d)
    return out


def plug_tilt(take, cfg=SceneConfig()):
    """記録した関節角から、判断ごとの「コンセントに対するプラグの上下の傾き」[rad] を求める。正 = 刃先が下がる向き。"""
    m = mujoco.MjModel.from_xml_string(build_xml(cfg))
    d, b, R = mujoco.MjData(m), m.body("plug").id, np.asarray(take["out_mat"], float).reshape(3, 3).T
    out = []
    for q in take["q"][:: take["decim"]]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        a = R @ d.xmat[b].reshape(3, 3)[:, 0]
        out.append(-np.arctan2(a[2], a[0]))
    return np.array(out)


def tilt_command(take):
    """記録した行動から、判断ごとの傾きの指令 [rad] を求める。環境と同じく、1 判断ごとに上限で止める。"""
    c, x, out = EnvConfig(), 0.0, []
    for a in np.clip(take["act"][: take["end"], 4], -1, 1):
        x = float(np.clip(x + a * c.rot_rate[1] * take["decim"] * take["dt"], -c.rot_lim[1], c.rot_lim[1]))
        out.append(x)
    return np.array(out)


# ---- セット ----------------------------------------------------------------------
def _tex(kind, n=512, seed=0):
    """床板と壁紙の模様を作る。"""
    rng = np.random.default_rng(seed)
    if kind == "floor":
        img = np.zeros((n, n, 3))
        plank = n // 4
        for i in range(4):
            tone = 0.80 + 0.20 * rng.random()
            grain = np.cumsum(rng.normal(0, 1, (plank, 1)), 0)
            wave = np.sin(np.linspace(0, 2 * np.pi, n))[None] * 2
            g = np.sin((np.arange(plank)[:, None] + wave + grain * 0.6) * 0.35) * 0.05
            col = np.array([0.50, 0.35, 0.23]) * (tone + g[..., None])
            img[i * plank:(i + 1) * plank] = col
            img[i * plank:i * plank + 3] *= 0.45
            cut = rng.integers(n)
            img[i * plank:(i + 1) * plank, cut:cut + 3] *= 0.45
        return (img.clip(0, 1) * 255).astype(np.uint8)
    noise = rng.normal(0, 1, (n, n))
    for _ in range(2):
        noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, 1, 1) + np.roll(noise, -1, 0)) / 4
    img = np.array([0.80, 0.79, 0.75]) * (1 + 0.018 * noise[..., None] / noise.std())
    return (img.clip(0, 1) * 255).astype(np.uint8)


def _ring(r, z, k=40):
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(k, z)]


def build_stage(cfg=SceneConfig(), name="room") -> mujoco.MjModel:
    """ロボットのシーンに、壁・床・机・ランプ・月明かりを加える。どれも接触しない飾り。"""
    root = ET.fromstring(build_xml(cfg, visual=True))
    root.set("model", name)
    asset, world = root.find("asset"), root.find("worldbody")
    fmt = lambda *v: " ".join(f"{float(x):.5g}" for x in v)
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1080")
    ET.SubElement(vis, "quality", shadowsize="8192", offsamples="8")
    ET.SubElement(vis, "map", znear="0.01", zfar="30")
    ET.SubElement(vis, "headlight", ambient="0 0 0", diffuse="0 0 0", specular="0 0 0")

    ET.SubElement(asset, "texture", name="floor", type="2d", file="floor.png")
    ET.SubElement(asset, "texture", name="paper", type="2d", file="paper.png")
    mats = dict(
        m_floor=dict(texture="floor", texrepeat="5 5", specular="0.25", shininess="0.4", reflectance="0.04"),
        m_wall=dict(texture="paper", texrepeat="4 4", texuniform="true", specular="0.05"),
        m_base=dict(rgba="0.92 0.91 0.88 1"),
        m_wood=dict(rgba="0.42 0.28 0.18 1", specular="0.3", shininess="0.5"),
        m_metal=dict(rgba="0.25 0.25 0.27 1", specular="0.8", shininess="0.7"),
        m_shade=dict(rgba="0.96 0.88 0.72 1", emission="0"),
        m_plate=dict(rgba="0.95 0.94 0.90 1", specular="0.3", shininess="0.5"),
        m_line=dict(rgba="0.62 0.61 0.58 1"),
        m_hole=dict(rgba="0.06 0.06 0.06 1", specular="0"),
        m_plug=dict(rgba="0.16 0.17 0.19 1", specular="0.4", shininess="0.5"),
        m_blade=dict(rgba="0.93 0.76 0.40 1", specular="0.9", shininess="0.8"),
    )
    for k, v in mats.items():
        ET.SubElement(asset, "material", name=k, **v)
    shade = np.r_[_ring(0.085, 0.0), _ring(0.055, 0.13)]
    ET.SubElement(asset, "mesh", name="shade", vertex=" ".join(f"{x:.5f}" for x in shade.flatten()))

    deco = dict(contype="0", conaffinity="0", mass="0", group="2")

    def geom(parent, type_, size, pos, mat, **kw):
        ET.SubElement(parent, "geom", type=type_, size=fmt(*size), pos=fmt(*pos), material=mat, **{**deco, **kw})

    # 壁: コンセントのまわりを開けた 4 枚の板。実際の穴の位置がどこでもプレートで隠れる
    wall = ET.SubElement(world, "body", name="wall", mocap="true", pos="0.52 0 0.4")
    hy, hz, big, t = 0.022, 0.047, 2.0, 0.03
    face = dict(quat=fmt(0.5**0.5, 0, -(0.5**0.5), 0), group="1")  # 板の z 面を室内へ向ける (模様が正しく貼られる)
    for sgn in (1, -1):
        geom(wall, "box", (big, (4 - hy) / 2, t), (t, sgn * (4 + hy) / 2, 0), "m_wall", **face)
        geom(wall, "box", ((big - hz) / 2, hy, t), (t, 0, sgn * (big + hz) / 2), "m_wall", **face)
    geom(wall, "box", (0.002, hy, hz), (0.03, 0, 0), "m_hole", group="1")
    geom(wall, "box", (0.006, 4, 0.03), (-0.006, 0, -0.37), "m_base", group="1")

    # プレートの見た目 (枠線と穴の奥)
    outlet = next(b for b in world.iter("body") if b.get("name") == "outlet")
    for g in outlet.findall("geom"):
        g.attrib.pop("rgba", None)
        g.set("material", "m_plate")
    for y, z, sy, sz in ((0, 0.022, 0.0125, 0.0004), (0, -0.022, 0.0125, 0.0004), (0.0125, 0, 0.0004, 0.022), (-0.0125, 0, 0.0004, 0.022)):
        geom(outlet, "box", (0.0001, sy, sz), (0, y, z), "m_line")
    geom(outlet, "box", (0.0005, 0.012, 0.006), (cfg.plate_depth, 0, 0), "m_hole", group="1")

    plug = next(b for b in world.iter("body") if b.get("name") == "plug")
    for g in plug.findall("geom"):
        g.attrib.pop("rgba", None)
        g.set("material", "m_blade" if g.get("name").startswith("blade") else "m_plug")

    for b in world.iter("body"):  # 腕の根元側。手元のアップには映らないので、描くのを省けるよう分けておく
        if b.get("name") in {f"link{i}" for i in range(6)}:
            for g in b.findall("geom"):
                if g.get("class") == "visual":
                    g.set("group", "5")

    ET.SubElement(world, "geom", type="plane", size="5 5 0.1", pos="-0.5 0 0", material="m_floor", **{**deco, "group": "4"})
    # 机とランプ (床と同じ group 4: 断面を見せるときは隠す)
    x, y, z = LAMP
    geom(world, "box", (0.16, 0.19, 0.012), (x, y, z - 0.012), "m_wood", group="4")
    for sx in (-1, 1):
        for sy in (-1, 1):
            geom(world, "box", (0.012, 0.012, (z - 0.024) / 2), (x + sx * 0.14, y + sy * 0.17, (z - 0.024) / 2), "m_wood", group="4")
    geom(world, "cylinder", (0.05, 0.008), (x, y, z + 0.008), "m_metal", group="4")
    geom(world, "cylinder", (0.006, 0.09), (x, y, z + 0.10), "m_metal", group="4")
    ET.SubElement(world, "geom", type="mesh", mesh="shade", pos=fmt(x, y, z + 0.16), material="m_shade", **{**deco, "group": "4"})
    # 窓枠: 月明かりの影を作るためだけのもの (画面には入らない)
    wx, wy, wz = -1.25, 1.35, 1.55
    for off, size in (((0, 0, 0), (0.02, 0.46, 0.02)), ((0, 0, 0), (0.02, 0.02, 0.46)),
                      ((0, 0, 1.1), (0.02, 1.7, 0.7)), ((0, 0, -1.1), (0.02, 1.7, 0.7)),
                      ((0, 1.1, 0), (0.02, 0.7, 0.46)), ((0, -1.1, 0), (0.02, 0.7, 0.46))):
        geom(world, "box", size, (wx + off[0], wy + off[1], wz + off[2]), "m_hole", name=f"win{off[1]}{off[2]}{size[1]}")

    # 明かり: 0 月 (窓ごし), 1 部屋の薄明かり, 2 ランプ (下向き・影あり), 3 ランプ (全体), 4・5 観客用の明かり
    L = lambda **k: ET.SubElement(world, "light", **k)
    src, aim = np.array([-2.9, 2.75, 2.45]), np.array([0.52, -0.55, 0.62])
    L(name="moon", pos=fmt(*src), dir=fmt(*(aim - src)), type="spot", cutoff="28", exponent="1", castshadow="true", attenuation="1 0 0")
    L(name="fill", pos="-1.5 -1.0 2.5", dir="0.6 0.2 -0.8", type="directional", castshadow="false")
    L(name="lamp", pos=fmt(x, y, z + 0.40), dir="0.25 0.75 -0.55", type="spot", cutoff="80", exponent="1", castshadow="true", attenuation="1 0.25 0.1")
    L(name="glow", pos=fmt(x - 0.05, y + 0.05, z + 0.25), dir="0 0 -1", type="spot", cutoff="180", exponent="0", castshadow="false", attenuation="1 0.6 0.5")
    L(name="key", pos="0.0 -0.95 1.05", dir="0.50 0.45 -0.65", type="spot", cutoff="22", exponent="0", castshadow="true", attenuation="1 0 0")
    L(name="rim", pos="-0.6 1.3 1.2", dir="0.6 -0.6 -0.4", type="directional", castshadow="false")

    from PIL import Image
    import io
    files = {}
    for k in ("floor", "paper"):
        buf = io.BytesIO()
        Image.fromarray(_tex(k)).save(buf, "PNG")
        files[f"{k}.png"] = buf.getvalue()
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)


class Stage:
    """関節角などを受け取り、好きなカメラと明かりで 1 枚描く。"""

    #        月              薄明かり              ランプ             ランプ全体         観客用 1            観客用 2           環境光
    DARK = ((.40, .50, .82), (.10, .13, .22), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (.080, .096, .160))
    LIT = ((.10, .12, .18), (.06, .055, .05), (.80, .62, .38), (.62, .47, .28), (0, 0, 0), (0, 0, 0), (.16, .13, .10))
    SHOW = ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (.62, .62, .62), (.30, .32, .38), (.22, .22, .24))

    def __init__(self, cfg=SceneConfig(), name="room"):
        self.m = build_stage(cfg, name)
        self.d = mujoco.MjData(self.m)
        self.r = {}
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        self.mid = {b: self.m.body(b).mocapid[0] for b in ("outlet", "wall")}
        self.shade = self.m.material("m_shade").id
        self.plug = self.m.body("plug").id
        self.plate = [self.m.geom(f"o_{k}").id for k in ("center", "left", "right", "top", "bottom")]

    def pose(self, q, take):
        d = self.d
        d.qpos[:] = q
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(take["out_mat"], float).flatten())
        o, w = self.mid["outlet"], self.mid["wall"]
        d.mocap_pos[o], d.mocap_quat[o] = take["out_pos"], quat
        d.mocap_pos[w] = (take["out_pos"][0] + PROTRUDE, take["nominal"][1], take["nominal"][2])
        mujoco.mj_forward(self.m, d)

    def _light(self, mode, glow):
        mix = lambda a, b, s: [np.asarray(x) * (1 - s) + np.asarray(y) * s for x, y in zip(a, b)]
        v = self.SHOW if mode == "show" else mix(self.DARK, self.LIT, glow)
        for i in range(6):
            self.m.light_diffuse[i] = v[i]
            self.m.light_specular[i] = np.asarray(v[i]) * 0.35
            self.m.light_active[i] = float(np.max(v[i])) > 0
        self.m.vis.headlight.ambient[:] = v[6]
        self.m.vis.headlight.active = 1
        self.m.mat_emission[self.shade] = 0.0 if mode == "show" else 1.0 * glow

    def cord(self, scene, n=60, r=0.0028):
        """プラグからランプへのコード (見た目だけ)。"""
        R, p = self.d.xmat[self.plug].reshape(3, 3), self.d.xpos[self.plug]
        a = p + R @ np.array([-0.017, 0, -0.009])
        e = LAMP + np.array([-0.03, 0.045, 0.004])
        edge = np.array([LAMP[0] - 0.02, LAMP[1] + 0.20, LAMP[2] + 0.004])
        pts = np.array([a, a + [-0.01, 0, -0.17], edge + [-0.02, 0.10, -0.20], edge])
        s = np.linspace(0, 1, n)[:, None]
        c = (1 - s) ** 3 * pts[0] + 3 * (1 - s) ** 2 * s * pts[1] + 3 * (1 - s) * s**2 * pts[2] + s**3 * pts[3]
        c = np.r_[c, np.linspace(edge, e, 6)[1:]]
        for u, v in zip(c[:-1], c[1:]):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array([.13, .13, .14, 1], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, u, v)
            scene.ngeom += 1

    def shot(self, cam, size, mode="room", glow=0.0, plate_alpha=1.0, fovy=45.0, cord=True, table=True, wall=True):
        if size not in self.r:
            self.r[size] = mujoco.Renderer(self.m, size[1], size[0])
        self._light(mode, glow)
        mat = self.m.material("m_plate").id
        self.m.mat_rgba[mat, 3] = plate_alpha
        self.m.vis.global_.fovy = fovy
        self.opt.geomgroup[1], self.opt.geomgroup[4], self.opt.geomgroup[5] = wall, table, mode != "show"
        mujoco.mj_forward(self.m, self.d)
        r = self.r[size]
        r.update_scene(self.d, cam, self.opt)
        if cord:
            self.cord(r.scene)
        return r.render().copy()


def camera(look, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:], c.distance, c.azimuth, c.elevation = look, dist, az, el
    return c
