"""レポート用の写真つきの図 (停電した部屋の前後、探り方の 4 段階) と、探り方の統計 (behavior.json) を作る。

  python scripts/make_story.py record    # 学習した AI を 160 回動かして記録する (CPU で 1〜2 分)
  python scripts/make_story.py           # 記録から、図と統計を作る
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blackout_plug import hud  # noqa: E402
from blackout_plug.build import make_env  # noqa: E402
from blackout_plug.env import EnvConfig  # noqa: E402
from blackout_plug.film import Stage, camera, plug_tilt, record, tilt_command  # noqa: E402
from blackout_plug.nets import load_agent  # noqa: E402
from blackout_plug.ppo import PolicyActor  # noqa: E402
from blackout_plug.scene import BLADE_PITCH, BLADE_T, BLADE_W, SceneConfig  # noqa: E402

INK, SUB = (25, 25, 25), (102, 102, 102)


# ---- 記録 ------------------------------------------------------------------------
def attempt(job):
    """1 組の試行をシミュレーションして記録する (別プロセスで並列に動かす)。"""
    ckpt, off, seed = job
    torch.set_num_threads(2)
    env = make_env("cpu", len(off), cfg=EnvConfig(), seed=seed, poses=4)
    return record(env, PolicyActor(env, load_agent(ckpt)[0]), off)


def do_record(a):
    """16 回は細かく記録し、144 回は推定マップの統計にだけ使う。"""
    rng = np.random.default_rng(a.seed)
    off, more = rng.uniform(-12e-3, 12e-3, (16, 2)), rng.uniform(-12e-3, 12e-3, (144, 2))
    jobs = [(a.ckpt, off[h * 8:h * 8 + 8], a.seed + h) for h in (0, 1)] + [(a.ckpt, more[i * 36:(i + 1) * 36], a.seed + 10 + i) for i in range(4)]
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(attempt, jobs))
    main = R[0] + R[1]
    rest = [dict(belief=k["belief"][: k["end"]].astype(np.float16), end=k["end"], ok=k["ok"]) for r in R[2:] for k in r]
    # 図にするのは、かかった時間が 4 秒にいちばん近い成功した回
    show = min((i for i, k in enumerate(main) if k["ok"]), key=lambda i: abs(main[i]["end"] - 80))
    a.takes.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(main=main, rest=rest, show=show), open(a.takes, "wb"))
    print(f"{a.takes}: {sum(k['ok'] for k in main + rest)} / {len(main + rest)} 回 成功, 図にする回 {show}")


# ---- 図 --------------------------------------------------------------------------
class Clip:
    """1 回の試行の記録を、手探りを始めてからの時刻 [s] で参照する。"""

    def __init__(self, take):
        self.k, self.dt, self._tilt = take, take["dt"], plug_tilt(take)
        self.t_end = take["end"] * take["decim"] * self.dt  # 成功と判定した時刻

    def q(self, t):
        return self.k["q"][min(int(round(t / self.dt)), len(self.k["q"]) - 1)]

    def map(self, t):
        """そのときの推定マップと、それまでに刃先が通った道。"""
        i = min(int(t / self.dt), len(self.k["w"]) - 1)
        return self.k["belief"][min(i // self.k["decim"], len(self.k["belief"]) - 1)], self.k["tip"][: i + 1 : 8]

    def tilt(self, t):
        return self._tilt[min(int(t / self.dt) // self.k["decim"], len(self._tilt) - 1)]


def two_spots(belief):
    """推定マップの候補が、離れた 2 か所に分かれた最初の判断の番号と、2 か所の間隔 (横, 縦) [mm] (なければ None)。"""
    g = np.linspace(-15, 15, 25)
    P, run = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2), 0
    for j, q in enumerate(belief.astype(float)):
        q = q / q.sum()
        i = q.argmax()
        far = np.where(np.linalg.norm(P - P[i], axis=1) > 7, q, 0).argmax()
        m1, m2 = (q[np.linalg.norm(P - P[x], axis=1) < 3.5].sum() for x in (i, far))
        run = run + 1 if m1 + m2 > 0.8 and m2 > 0.15 else 0
        if run == 2:
            return j - 1, np.abs(P[i] - P[far])
    return None


def moments(c):
    """片方の刃だけが掛かった時刻と、そのあと壁から離れた時刻。"""
    k, step = c.k, c.k["decim"] * c.dt
    j = two_spots(k["belief"][: k["end"]])[0]
    F = np.linalg.norm(k["w"][: k["end"] * k["decim"]], axis=1).reshape(k["end"], -1).mean(1)
    return j * step, next(i for i in range(j, k["end"]) if F[i] < 0.3) * step


def cutaway(st, c, view, size, fovy, scene=SceneConfig()):
    """プレートを透かしたアップ。view: "side" = 真横から、"top" = 真上から。穴の輪郭を白い線で重ねる。"""
    k = c.k
    pos, R = np.asarray(k["out_pos"], float), np.asarray(k["out_mat"], float).reshape(3, 3)
    look = np.array([pos[0] - 0.012, *(np.asarray(k["nominal"])[1:] + pos[1:]) / 2])
    az, el = dict(side=(90, 0), top=(0, -89.9))[view]
    im = st.shot(camera(look, 0.9, az, el), size, mode="show", fovy=fovy, table=False, cord=False, wall=False, plate_alpha=0.30)
    im[im.max(-1) < 4] = (14, 17, 30)
    img = Image.fromarray(im)
    a, e = np.radians((az, el))
    f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = np.array([np.sin(a), -np.cos(a), 0.0])
    u, s = np.cross(r, f), size[1] / 2 / np.tan(np.radians(fovy / 2))

    def px(p):
        d = R @ np.array(p) + pos - (look - 0.9 * f)
        return size[0] / 2 + s * (d @ r) / (d @ f), size[1] / 2 - s * (d @ u) / (d @ f)

    x1, w, h = scene.plate_depth, (BLADE_T + scene.clear_t) / 2, (BLADE_W + scene.clear_w) / 2
    if view == "side":
        holes = [[(0, 0, -h), (0, 0, h), (x1, 0, h), (x1, 0, -h)]]
    else:
        holes = [[(0, y - w, 0), (0, y + w, 0), (x1, y + w, 0), (x1, y - w, 0)] for y in (-BLADE_PITCH / 2, BLADE_PITCH / 2)]
    dr = ImageDraw.Draw(img)
    for q in holes:
        dr.line([px(p) for p in q + q[:1]], fill=hud.INK, width=2)
    return img


def room(st, c, out):
    """停電中 → 点灯後。"""
    w, h = 940, 620
    img = Image.new("RGB", (w * 2 + 20, h), (255, 255, 255))
    cam = camera((0.30, -0.52, 0.42), 1.42, 40.3, -17)
    for i, (t, g, s) in enumerate(((1.0, 0.0, "停電中: 手探りで穴を探す"), (c.t_end + 0.92, 1.0, "挿さると、ランプが点く"))):
        st.pose(c.q(t), c.k)
        im = Image.fromarray(st.shot(cam, (w, h), glow=g))
        hud.text(ImageDraw.Draw(im), (24, h - 24), s, 36, hud.INK, bold=True, anchor="ls", shadow=True)
        img.paste(im, (i * (w + 20), 0))
    img.save(out / "room.png")


def story(st, c, out):
    """探り方の 4 段階。上から、真横・真上の断面と、AI の推定マップ。"""
    half, lift = moments(c)
    ts = (1.2, half + 0.20, lift + 0.15, c.t_end)
    heads = ("1 傾けてなぞる", "2 片方の刃だけ掛かる", "3 離れて、もう一方へ", "4 傾きを戻して挿す")
    w, gap, h1, h2, h3, left = 460, 14, 236, 300, 396, 44  # 地図は、下の空いた部分を切り取る
    y1, y2, y3 = 60, 60 + h1 + gap, 60 + h1 + h2 + 2 * gap
    img = Image.new("RGB", (left + w * 4 + gap * 3, y3 + h3 + 44), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    for y, h, s in ((y1, h1, "真横"), (y2, h2, "真上"), (y3, h3, "AI の地図")):  # 行の名前 (縦書き)
        lb = Image.new("RGB", (h, 36), (255, 255, 255))
        hud.text(ImageDraw.Draw(lb), (h / 2, 18), s, 28, SUB, anchor="mm")
        img.paste(lb.rotate(90, expand=True), (0, y))
    for i, (t, s) in enumerate(zip(ts, heads)):
        x = left + i * (w + gap)
        st.pose(c.q(t), c.k)
        hud.text(dr, (x, 4), s, 34, INK, bold=True)
        for y, h, v in ((y1, h1, "side"), (y2, h2, "top")):
            img.paste(cutaway(st, c, v, (w * 2, h * 2), 0.0105 * h).resize((w, h), Image.LANCZOS), (x, y))
        img.paste(hud.belief_map(w, *c.map(t), hole=c.k["offset"]).crop((0, 0, w, h3)), (x, y3))
        hud.text(dr, (x, y3 + h3 + 8), f"{t:.1f} 秒", 28, SUB)
        hud.text(dr, (x + w, y3 + h3 + 8), f"傾き {abs(np.degrees(c.tilt(t))):.0f} 度", 28, SUB, anchor="ra")
    img.save(out / "story.png")


# ---- 統計 ------------------------------------------------------------------------
def behavior(D):
    """記録した試行から、本文で使う数字を求める。力と傾きは 16 回、推定マップは残りの 144 回も合わせて数える。"""
    lim = EnvConfig().rot_lim[1]
    touch, end, seat, back = [], [], [], []
    for k in D["main"]:
        n, m = k["end"], k["decim"]
        tilt, depth = np.degrees(plug_tilt(k)), k["depth"][::m][:n] * 1e3
        force = np.linalg.norm(k["w"], axis=1)
        on = (force[: n * m].reshape(n, m).mean(1) > 0.5) & (np.abs(depth) < 1.5) & (depth < 0.3)  # 壁に触れて、まだ入っていない
        touch += tilt[:n][on].tolist()
        end.append(tilt[n])
        seat.append(force[n * m:].max())  # 成功と判定したあと、奥に突き当たるときの力
        c = tilt_command(k)
        i = np.where(c > lim - 0.002)[0].max()  # 指令が最後に上限だったとき
        assert (c[i:] < np.radians(1)).any(), "傾きを戻さずに終わった回がある"
        back.append(np.argmax(c[i:] < np.radians(1)) * m * k["dt"])  # そこから 1 度未満に戻すまでの時間
    K = D["main"] + D["rest"]
    two = [(q[1][0], k["ok"]) for k in K if (q := two_spots(k["belief"][: k["end"]])) is not None]
    return dict(n=len(end), touch_tilt=float(np.median(touch)), touch_tilt_90=np.percentile(touch, [5, 95]).tolist(), end_tilt=float(np.median(end)), back_time=float(np.median(back)), seat_force=[float(min(seat)), float(max(seat))],
                two_all=len(K), two_n=len(two), two_ok=sum(q[1] for q in two), two_gap=float(np.median([q[0] for q in two])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", choices=["record", "draw"], default="draw")
    ap.add_argument("--ckpt", default="runs/main/last.pt")
    ap.add_argument("--takes", type=Path, default=Path("runs/story/takes.pkl"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    if a.what == "record":
        do_record(a)
        sys.exit()
    D, st = pickle.load(open(a.takes, "rb")), Stage()
    a.out.mkdir(parents=True, exist_ok=True)
    c = Clip(D["main"][D["show"]])
    room(st, c, a.out)
    story(st, c, a.out)
    r = behavior(D)
    (a.out / "behavior.json").write_text(json.dumps(r, indent=1) + "\n")
    print("room.png, story.png, behavior.json", r)
