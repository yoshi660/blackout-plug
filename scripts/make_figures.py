"""レポート用のグラフを作る。

  python scripts/make_figures.py --compare runs/compare --log runs/main/log.json --tilt runs/tilt.json --out docs/figures

色と印は方式ごとに固定 (強化学習 = 青●、推定 AI = 橙■、なぞるだけ = 緑▲、らせん = 黄◆)。
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ORDER = ("policy", "sweep_ai", "sweep", "spiral")
NAMES = dict(policy="強化学習 (提案)", sweep_ai="なぞる + 推定AI", sweep="傾けてなぞる (AIなし)", spiral="らせん探索 (AIなし)")
LIGHT = dict(policy="#257de0", sweep_ai="#f47230", sweep="#00b894", spiral="#f2a600")  # 白地用
MARK = dict(policy=("o", 5.8), sweep_ai=("s", 5.2), sweep=("^", 6.2), spiral=("D", 4.9))  # 印の形と大きさ。白黒でも区別できるように
INK, SUB, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"


def setup():
    for d, names in (("C:/Windows/Fonts", ("BIZ-UDGothicR.ttc", "BIZ-UDGothicB.ttc")), ("/usr/share/fonts/opentype/noto", ("NotoSansCJK-Regular.ttc",))):
        for f in names:
            if (Path(d) / f).exists():
                fm.fontManager.addfont(str(Path(d) / f))
    have = {f.name for f in fm.fontManager.ttflist}
    plt.rcParams.update({"font.family": next((n for n in ("BIZ UDGothic", "Noto Sans CJK JP") if n in have), "sans-serif"), "font.size": 9.5,
                         "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "axes.unicode_minus": False, "savefig.dpi": 200})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)
    print(path.name)


def ci(p, n):
    """成功率の 95% 信頼区間の半幅。"""
    return 1.96 * np.sqrt(p * (1 - p) / n)


def summary12(S, T):
    """穴のずれ ±12 mm で 30 秒まで待った実験から、方式ごとの代表値を出す。時間は成功した回の中央値。"""
    return {q["method"]: dict(in10=float((T[f"offset|12|{q['method']}"] <= 10).mean()), **q) for q in S if q["cond"] == "offset" and q["value"] == 12}


def legend(fig, ms, y=1.01, x=0.5):
    h = [plt.Line2D([], [], color=LIGHT[m], lw=2.4, marker=MARK[m][0], ms=MARK[m][1] + 0.8, mec=SURF, mew=1) for m in ms]
    fig.legend(h, [NAMES[m] for m in ms], loc="upper center", ncol=len(ms), frameon=False, bbox_to_anchor=(x, y), handlelength=1.9, columnspacing=1.8, labelcolor=INK)


def fig_success(S, T, out):
    """穴のずれごとの「時間内に挿せた割合」。"""
    ms = [m for m in ORDER if f"offset|12|{m}" in T]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
    x = np.linspace(0, 20, 500)
    for a, off in zip(ax, (4, 8, 12)):
        for m in ms[::-1]:
            t = T[f"offset|{off}|{m}"]
            a.plot(x, [(t <= v).mean() * 100 for v in x], color=LIGHT[m], lw=2.6 if m == "policy" else 1.8)
            a.plot(k := np.array([2.5, 7.5, 12.5, 17.5]), [(t <= v).mean() * 100 for v in k], color=LIGHT[m], ls="", marker=MARK[m][0], ms=MARK[m][1], mec=SURF, mew=1.2)
        a.set(title=f"穴のずれ ±{off} mm", xlim=(0, 20), ylim=(0, 102), xticks=(0, 5, 10, 15, 20), xlabel="探し始めてからの時間 [秒]")
    ax[0].set_ylabel("挿せた割合 [%]")
    legend(fig, ms)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.17, wspace=0.09)
    save(fig, out / "success.png")


def sec(t):
    """秒の表示。四捨五入で小数 1 桁 (そのまま書式に渡すと、7.35 が 7.3 になることがある)。"""
    return f"{t + 1e-6:.1f}"


def fig_force(S, T, out):
    """穴のずれ ±12 mm での成功率・時間・接触力を、方式ごとに棒で比べる。"""
    r = summary12(S, T)
    ms = [m for m in ORDER if m in r]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 1.9), sharey=True)
    y = np.arange(len(ms))[::-1]
    for a, (key, scale, unit, title) in zip(ax, (("in10", 100, "%", "10 秒以内に挿せた割合"), ("time_median", 1, "秒", "挿すまでの時間 (中央値)"), ("peak_median", 1, "N", "接触力の最大値 (中央値)"))):
        v = np.array([r[m][key] * scale for m in ms])
        a.barh(y, v, color=[LIGHT[m] for m in ms], height=0.5)
        for yy, q in zip(y, v):
            a.text(q + v.max() * 0.025, yy, f"{sec(q)} {unit}" if unit == "秒" else f"{q:.0f} {unit}", va="center", color=INK, fontsize=9.5)
        a.set(title=title, xlim=(0, v.max() * 1.32), xticks=[])
        a.grid(False)
        a.spines["bottom"].set_visible(False)
    ax[0].set_yticks(y, [NAMES[m] for m in ms], color=INK)
    fig.subplots_adjust(left=0.215, right=0.99, top=0.86, bottom=0.03, wspace=0.10)
    save(fig, out / "summary.png")


def fig_robust(S, out):
    """学習していない条件 (摩擦・傾き・すき間) での成功率。灰色の帯は学習時の範囲。"""
    ms = [m for m in ORDER if any(q["method"] == m and q["cond"] == "friction" for q in S)]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
    # 傾きは「上下・左右とも ±その角度の範囲でランダム」、すき間は刃の厚さ方向の両側の合計
    for a, (c, title, lab, band) in zip(ax, (("friction", "刃とコンセントの摩擦", "摩擦係数", (0.15, 0.45)), ("tilt", "コンセントの傾き", "傾きの範囲 [±度]", (0, 1.5)),
                                             ("clearance", "穴と刃のすき間", "すき間 (両側の合計) [mm]", (0.78, 0.82)))):
        a.axvspan(*band, color="#efefef", lw=0)
        for m in ms[::-1]:
            q = sorted((q["value"], q["success"], q["n"]) for q in S if q["method"] == m and q["cond"] == c)
            v, p, n = map(np.array, zip(*q))
            a.fill_between(v, (p - ci(p, n)) * 100, (p + ci(p, n)) * 100, color=LIGHT[m], alpha=0.12, lw=0)
            a.plot(v, p * 100, color=LIGHT[m], marker=MARK[m][0], ms=MARK[m][1], mec=SURF, mew=1.2, lw=2.6 if m == "policy" else 1.8)
        a.set(title=title, xlabel=lab, ylim=(0, 102))
    ax[0].set_ylabel("10 秒以内に挿せた割合 [%]")
    ax[0].text(0.30, 3, "学習した範囲", ha="center", va="bottom", fontsize=8.5, color=SUB)
    legend(fig, ms)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.17, wspace=0.09)
    save(fig, out / "robust.png")


def fig_learning(L, out):
    """学習曲線。"""
    st = np.array([r["steps"] for r in L]) / 1e6
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 1.95))
    for a, (k, title, s) in zip(ax, (("offset", "穴のずれ [±mm]", 1), ("succ", "成功率 [%]", 100), ("est_err", "推定の誤差 [mm]", 1), ("peak", "接触力の最大値 [N]", 1))):
        y = np.array([np.nan if r.get(k) is None else r[k] for r in L], float) * s
        if k != "offset":  # 始めの約 5 秒 (32 歩 x 3 回) は時間切れがまだ起こりえず、成功した試行だけの集計になるので描かない
            y[[r["it"] * 32 < 100 for r in L]] = np.nan
        a.plot(st, y, color=LIGHT["policy"], lw=1.8)
        a.set(title=title, xlabel="経験した行動の数 [百万回]", ylim=(0, np.nanmax(y) * 1.1 if k != "succ" else 102), xlim=(0, st[-1]))
        a.xaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        a.title.set_fontsize(9)
        a.xaxis.label.set_fontsize(8)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.86, bottom=0.22, wspace=0.27)
    save(fig, out / "learning.png")


def fig_tilt(R, out):
    """プラグの傾きと、刃が穴に引っかかった高さの範囲。"""
    fig, a = plt.subplots(figsize=(3.6, 2.5))
    dz = np.array(R[0]["dz"])
    C = np.array([r["caught"] for r in R])
    n = C.sum(1)
    a.bar(np.arange(len(R)), n * (dz[1] - dz[0]), color=LIGHT["policy"], width=0.5)
    for i, v in enumerate(n * (dz[1] - dz[0])):
        a.text(i, v + 0.15, f"{v:.0f}", ha="center", color=INK)
    a.set_xticks(np.arange(len(R)), [f"{r['pitch']:.0f}" for r in R])
    a.set(xlabel="プラグの傾き [度]", ylabel="引っかかる高さの幅 [mm]", ylim=(0, 9), yticks=[])
    a.grid(False)
    a.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.18)
    save(fig, out / "tilt.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", default="runs/compare")
    ap.add_argument("--log", default="runs/main/log.json")
    ap.add_argument("--tilt", default="runs/tilt.json")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    setup()
    out = Path(a.out)
    if (Path(a.compare) / "summary.json").exists():
        S, T = json.loads((Path(a.compare) / "summary.json").read_text()), np.load(Path(a.compare) / "times.npz")
        conds = {q["cond"] for q in S}
        if "offset" in conds:
            fig_success(S, T, out)
            fig_force(S, T, out)
        if {"friction", "tilt", "clearance"} <= conds:
            fig_robust(S, out)
    if Path(a.log).exists():
        fig_learning(json.loads(Path(a.log).read_text()), out)
    if Path(a.tilt).exists():
        fig_tilt(json.loads(Path(a.tilt).read_text()), out)
