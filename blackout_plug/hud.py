"""図に描き込む部品: 文字と、穴の位置の推定マップ。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, CYAN = (238, 240, 245), (96, 205, 255)
FONTS = {True: ("BIZ-UDGothicB.ttc", "NotoSansCJK-Bold.ttc"), False: ("BIZ-UDGothicR.ttc", "NotoSansCJK-Regular.ttc")}


@lru_cache(None)
def font(size: int, bold: bool = False):
    for name in FONTS[bold]:
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/opentype/noto"):
            if (Path(d) / name).exists():
                return ImageFont.truetype(str(Path(d) / name), size)
    return ImageFont.load_default(size)


def text(dr, xy, s, size=28, fill=INK, bold=False, anchor="la", shadow=False):
    if shadow:
        dr.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor, stroke_width=max(2, size // 11), stroke_fill=(0, 0, 0))
    else:
        dr.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


# 暗闇 → 橙 → 白。灯りがともるほど「ここだ」という確信が強い
_STOPS = np.array([[14, 17, 30], [58, 32, 46], [150, 66, 38], [246, 158, 60], [255, 244, 205]], float)


def glow_map(v):
    x = np.clip(v, 0, 1) * (len(_STOPS) - 1)
    i = np.minimum(x.astype(int), len(_STOPS) - 2)
    f = (x - i)[..., None]
    return (_STOPS[i] * (1 - f) + _STOPS[i + 1] * f).astype(np.uint8)


def belief_map(size, prob, path, hole=None, half=15.0, view=20.0, area=12.0):
    """prob (625,) を壁に向かって見た向き (左 = y の正) で描く。path は刃先の軌跡 [m]。

    half: 推定マップの範囲、view: 画面に出す範囲、area: 穴の中心がありうる範囲 (細い枠)。どれも ± [mm]。
    """
    n = 25
    img = Image.new("RGB", (size, size), (14, 17, 30))
    if prob is not None:
        g = prob.reshape(n, n).T[::-1, ::-1]  # 行 = 上から z、列 = 左から y
        v = (g / max(float(g.max()), 0.02)) ** 0.6 * min(1.0, 0.45 + 2.2 * float(g.max()) ** 0.5)
        a = round((view - half) / (2 * view) * size)
        im = Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((size - 2 * a, size - 2 * a), Image.BICUBIC)
        img.paste(Image.fromarray(glow_map(np.asarray(im) / 255.0)), (a, a))
    dr = ImageDraw.Draw(img)
    px = lambda p: ((view - p[..., 0] * 1e3) / (2 * view) * size, (view - p[..., 1] * 1e3) / (2 * view) * size)
    a, b = (view - area) / (2 * view) * size, (view + area) / (2 * view) * size
    dr.rectangle([a, a, b, b], outline=(74, 84, 116))
    if len(path) > 1:
        x, y = px(path)
        pts = list(zip(x.tolist(), y.tolist()))
        dr.line(pts, fill=(70, 130, 165), width=2, joint="curve")
        dr.line(pts[-len(pts) // 6 - 2:], fill=CYAN, width=3, joint="curve")
    if hole is not None:
        x, y = px(np.asarray(hole))
        s = size / (2 * view)
        for sg in (-1, 1):  # 2 つの穴の形
            dr.rectangle([x + sg * 6.35 * s - 1.15 * s, y - 3.65 * s, x + sg * 6.35 * s + 1.15 * s, y + 3.65 * s], outline=INK, width=2)
        dr.line([(x - 5, y), (x + 5, y)], fill=INK, width=2)
        dr.line([(x, y - 5), (x, y + 5)], fill=INK, width=2)
    if len(path):
        x, y = px(path[-1])
        dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=CYAN, outline=(0, 0, 0))
    return img
