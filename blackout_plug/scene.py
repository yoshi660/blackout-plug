"""停電コンセント課題のシーン (MJCF) を組み立てる。

学習用 (visual=False) はメッシュを一切含まない小さな XML になるため、
Colab には XML 文字列だけを渡せばよい。画面と図に使うモデル (visual=True) は
MuJoCo Menagerie の Franka Panda のメッシュを加える。
慣性・関節・接触形状など力学に関わる要素は両者で同一。

座標の約束:
  プラグ座標系  x = 挿入方向, y = 左, z = 上 (原点は刃の付け根)
  コンセント座標系も同じ向きで、原点は 2 つの穴の中央・表面上
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
PANDA_DIR = ASSETS / "panda"

# 差込プラグの寸法 [m] (NEMA 1-15 / 日本の 2 極プラグと同じ系統)
BLADE_T = 1.5e-3  # 刃の厚さ (y)
BLADE_W = 6.3e-3  # 刃の幅   (z)
BLADE_L = 17.0e-3  # 刃の長さ (x)
BLADE_PITCH = 12.7e-3  # 2 枚の刃の間隔

# プラグの持ち手 (直方体) の半寸法 [m]
HOUSING = (0.011, 0.012, 0.009)
# 手先座標系から見た刃の付け根の位置 [m]
PLUG_Z_IN_HAND = 0.118
PLUG_MASS = 0.03

TORQUE_LIMIT = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)


@dataclass(frozen=True)
class SceneConfig:
    timestep: float = 0.002
    clear_t: float = 0.8e-3  # 刃の厚さ方向のすき間 (両側の合計) [m]
    clear_w: float = 1.0e-3  # 刃の幅方向のすき間 (両側の合計) [m]
    friction: float = 0.3
    plate_half: tuple[float, float] = (0.035, 0.060)  # プレートの半寸法 (y, z)
    plate_depth: float = 0.022
    solref: tuple[float, float] = (0.008, 1.0)  # 指やセンサのたわみを含めた接触の硬さ
    solimp: tuple[float, float, float] = (0.95, 0.99, 0.0005)
    cone: str = "elliptic"
    impratio: float = 1.0


def _f(*v) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


def outlet_boxes(cfg: SceneConfig) -> list[tuple[str, tuple, tuple]]:
    """2 つの長方形の穴が開いた板を 5 個の直方体で作る。(名前, 中心, 半寸法)"""
    y0 = BLADE_PITCH / 2
    ws = BLADE_T + cfg.clear_t
    hs = BLADE_W + cfg.clear_w
    hy, hz = cfg.plate_half
    hx = cfg.plate_depth / 2
    inner = y0 - ws / 2
    outer = y0 + ws / 2
    return [
        ("o_center", (hx, 0, 0), (hx, inner, hs / 2)),
        ("o_left", (hx, (outer + hy) / 2, 0), (hx, (hy - outer) / 2, hs / 2)),
        ("o_right", (hx, -(outer + hy) / 2, 0), (hx, (hy - outer) / 2, hs / 2)),
        ("o_top", (hx, 0, (hs / 2 + hz) / 2), (hx, hy, (hz - hs / 2) / 2)),
        ("o_bottom", (hx, 0, -(hs / 2 + hz) / 2), (hx, hy, (hz - hs / 2) / 2)),
    ]


def build_xml(cfg: SceneConfig = SceneConfig(), visual: bool = False) -> str:
    root = ET.parse(PANDA_DIR / "panda.xml").getroot()
    root.set("model", "blackout_plug")
    for tag in ("tendon", "equality", "actuator", "keyframe", "contact", "option"):
        for e in root.findall(tag):
            root.remove(e)

    world = root.find("worldbody")
    parents = {c: p for p in world.iter() for c in p}
    for e in list(world.iter()):
        if e.tag == "light":
            parents[e].remove(e)
        elif e.tag == "geom" and (not visual or e.get("class") != "visual"):
            parents[e].remove(e)
        elif e.tag == "joint" and e.get("class") == "finger":
            parents[e].remove(e)  # 指は把持位置で固定する
    if not visual:
        root.remove(root.find("asset"))
        root.find("compiler").attrib.pop("meshdir", None)
    else:
        root.find("compiler").set("meshdir", str(PANDA_DIR / "assets"))
        asset = root.find("asset")
        for m in list(asset.findall("mesh")):
            if (m.get("name") or "").endswith(("_c", "_c0", "_c1", "_c2")):
                asset.remove(m)

    opt = ET.Element(
        "option",
        timestep=_f(cfg.timestep),
        integrator="implicitfast",
        cone=cfg.cone,
        impratio=_f(cfg.impratio),
    )
    # 直方体どうしの接触を、CPU と GPU で同じ (最大 8 点の) 方式にそろえる
    ET.SubElement(opt, "flag", nativeccd="disable")
    root.insert(1, opt)

    bodies = {b.get("name"): b for b in world.iter("body")}
    bodies["left_finger"].set("pos", _f(0, HOUSING[1], 0.0584))
    bodies["right_finger"].set("pos", _f(0, -HOUSING[1], 0.0584))

    # --- プラグ (手先に固定) -------------------------------------------------
    # プラグの x, y, z 軸 = 手先の z, -y, x 軸
    s = np.sqrt(0.5)
    plug = ET.SubElement(
        bodies["hand"], "body", name="plug", pos=_f(0, 0, PLUG_Z_IN_HAND), quat=_f(0, s, 0, s)
    )
    ET.SubElement(
        plug, "inertial", pos=_f(-HOUSING[0], 0, 0), mass=_f(PLUG_MASS), diaginertia="4e-6 4e-6 4e-6"
    )
    contact = dict(
        friction=_f(cfg.friction, 0.005, 0.0001),
        solref=_f(*cfg.solref),
        solimp=_f(*cfg.solimp),
        condim="3",
    )
    plug_col = dict(contype="1", conaffinity="0", **contact)
    ET.SubElement(
        plug, "geom", name="housing", type="box", size=_f(*HOUSING), pos=_f(-HOUSING[0], 0, 0),
        rgba="0.93 0.93 0.90 1", **plug_col,
    )
    for name, sgn in (("blade_l", 1), ("blade_r", -1)):
        ET.SubElement(
            plug, "geom", name=name, type="box",
            size=_f(BLADE_L / 2, BLADE_T / 2, BLADE_W / 2),
            pos=_f(BLADE_L / 2, sgn * BLADE_PITCH / 2, 0),
            rgba="0.85 0.70 0.35 1", **plug_col,
        )
    ET.SubElement(plug, "site", name="tip", pos=_f(BLADE_L, 0, 0), size="0.001")

    # --- コンセント (mocap なので環境ごとに自由に置ける) -------------------------
    outlet = ET.SubElement(world, "body", name="outlet", mocap="true", pos="0.6 0 0.45")
    out_col = dict(contype="0", conaffinity="1", **contact)
    for name, pos, size in outlet_boxes(cfg):
        ET.SubElement(
            outlet, "geom", name=name, type="box", pos=_f(*pos), size=_f(*size),
            rgba="0.96 0.95 0.92 1", **out_col,
        )

    act = ET.SubElement(root, "actuator")
    for i, lim in enumerate(TORQUE_LIMIT, 1):
        ET.SubElement(
            act, "motor", name=f"torque{i}", joint=f"joint{i}", gear="1",
            ctrllimited="true", ctrlrange=_f(-lim, lim),
        )

    # 手首の 6 軸力覚センサ。値は刃先まわりに換算したもの
    sen = ET.SubElement(root, "sensor")
    ET.SubElement(sen, "force", name="force", site="tip")
    ET.SubElement(sen, "torque", name="torque", site="tip")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
