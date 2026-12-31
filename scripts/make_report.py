"""結果ファイルから数字を読み取り、レポートの PDF を作る。

  python scripts/make_report.py --account アカウント名 --repo URL --video URL --out "PAI応用2最終課題_アカウント名.pdf"

数字は runs/ の結果から自動で入る。PDF への変換には Microsoft Edge (または Chrome) を使う。
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import NAMES, ORDER, sec, summary12  # noqa: E402

# 工夫を外した比較の行 (名前, 学習ログ)
ABLATIONS = (("すべての工夫あり (提案)", "main/train_log.txt"), ("難しさの自動調整を外す", "no_curr/log.txt"), ("傾ける動きを外す", "no_tilt/log.txt"), ("推定マップを外す", "no_belief/log.txt"))
BROWSERS = ("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe")


def diagram():
    """図 1: 処理の流れ (SVG)。"""
    blocks = [("感じる", "手首の力 6 成分", "手先の位置"), ("覚える", "触った感触の記憶", "GRU 192 個"), ("思い描く", "穴の推定マップ", "25 × 25 マス"),
              ("決める", "速さ・押す力", "ひねり・傾き"), ("制御", "力と", "インピーダンス"), ("ロボット", "アームとプラグ", "壁とコンセント")]
    w, h, g, y = 125, 92, 25.0, 46
    s = ['<svg viewBox="0 0 890 206" width="100%" font-family="BIZ UDPGothic, Noto Sans CJK JP, sans-serif" fill="#191919">',
         '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5f5f5f"/></marker></defs>',
         f'<rect x="0" y="6" width="{4 * w + 3 * g + 12}" height="{h + 52}" rx="10" fill="#eaf2fd"/>', '<text x="14" y="29" font-size="16" font-weight="bold" fill="#1b64be">AI: 1 秒に 20 回</text>']
    for i, (a, b, c) in enumerate(blocks):
        x = 6 + i * (w + g)
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#fff" stroke="#9aa3b2" stroke-width="1.4"/>'
                 f'<text x="{x + w / 2}" y="{y + 28}" font-size="18" font-weight="bold" text-anchor="middle">{a}</text>'
                 f'<text x="{x + w / 2}" y="{y + 54}" font-size="14.5" text-anchor="middle">{b}</text><text x="{x + w / 2}" y="{y + 75}" font-size="14.5" text-anchor="middle">{c}</text>')
        if i < 5:
            s.append(f'<path d="M{x + w + 2} {y + h / 2}H{x + w + g - 3}" stroke="#5f5f5f" stroke-width="2" marker-end="url(#a)"/>')
    x5, x6 = 6 + 4 * (w + g) + w / 2, 6 + 5 * (w + g) + w / 2
    s.append(f'<text x="{x5}" y="{y - 10}" font-size="15" text-anchor="middle" fill="#5f5f5f">1 秒に 500 回</text>'
             f'<path d="M{x6} {y + h + 2}V186H{6 + w / 2}V{y + h + 6}" fill="none" stroke="#5f5f5f" stroke-width="2" marker-end="url(#a)"/>'
             f'<text x="{(x6 + x5) / 2 - 90}" y="179" font-size="15" text-anchor="middle" fill="#5f5f5f">触った結果が、また力として返ってくる</text></svg>')
    return "".join(s)


def evals(path):
    """学習ログの最後に出る評価 (穴のずれごと)。"""
    t = Path(path).read_text(encoding="utf-8")
    e = {int(m[1]): json.loads(m[2]) for m in re.finditer(r"eval offset ±(\d+) mm: (\{.*?\})", t)}
    for q in e.values():
        q["success"] = round(q["success"] * q["n"]) / q["n"]  # ログは 4 桁に丸めてあるので、成功した回数に戻す
    return e


def pct(p, d=1):
    return f"{100 * p:.{d}f}"


def table(head, rows, hi=None):
    h = "".join(f'<th{"" if i == 0 else " class=n"}>{c}</th>' for i, c in enumerate(head))
    b = "".join(f'<tr{" class=hi" if i == hi else ""}>' + "".join(f'<td{"" if j == 0 else " class=n"}>{c}</td>' for j, c in enumerate(r)) + "</tr>" for i, r in enumerate(rows))
    return f"<table class=num><thead><tr>{h}</tr></thead>{b}</table>"


def ablations(runs):
    """工夫を外して学習した結果 (学習ログの最後にある評価)。[(名前, {穴のずれ: 成績})]"""
    out = []
    for name, log in ABLATIONS:
        p = Path(runs) / log
        if p.exists() and 12 in (e := evals(p)):
            out.append((name, e))
    return out


def values(a):
    S, T = json.loads((Path(a.compare) / "summary.json").read_text()), np.load(Path(a.compare) / "times.npz")
    L, tilt = json.loads(Path(a.log).read_text()), json.loads(Path(a.tilt).read_text())
    for q in S:
        q["success"] = round(q["success"] * q["n"]) / q["n"]  # 4 桁に丸めてあるので、成功した回数に戻す
    r = summary12(S, T)
    me, sp = r["policy"], r["spiral"]
    width = [sum(q["caught"]) for q in tilt]
    get = lambda cond, m: {q["value"]: q["success"] for q in S if q["cond"] == cond and q["method"] == m}
    v = dict(diagram=diagram(), n12=f"{me['n']:,}", s12=pct(me["in10"]), t12=sec(me['time_median']), f12=f"{me['peak_median']:.0f}",
             t_spiral=sec(sp['time_median']), f_spiral=f"{sp['peak_median']:.0f}", ncmp=f"{sp['n']:,}",
             train_min=f"{L[-1]['min']:.0f}", train_steps=f"{L[-1]['steps'] / 1e4:,.0f}", train_days=f"{L[-1]['steps'] * 0.05 / 86400:.0f}",
             tilt0=str(width[0]), tiltmax=str(max(width)))
    rows = [[NAMES[m]] + [pct((T[f"offset|{o}|{m}"] <= 10).mean()) for o in (4, 8, 12)] + [pct(r[m]["success"]), sec(r[m]['time_median']), f"{r[m]['peak_median']:.0f}"] for m in ORDER]
    v["result_text"] = table(["方式", "±4 mm<br>10 秒以内 [%]", "±8 mm<br>10 秒以内 [%]", "±12 mm<br>10 秒以内 [%]", "±12 mm<br>30 秒以内 [%]", "±12 mm<br>時間 [秒]", "±12 mm<br>最大の力 [N]"], rows, hi=0) + a.text["result"]
    ab = ablations(a.runs)
    v["ablation"] = (table(["学習のさせ方", "±4 mm [%]", "±8 mm [%]", "±12 mm [%]", "±12 mm の時間 [秒]"],
                           [[n] + [pct(e[o]["success"]) for o in (4, 8, 12)] + ["—" if e[12]["time_median"] is None else sec(e[12]["time_median"])] for n, e in ab], hi=0) + a.text["ablation"]) if len(ab) > 1 else ""
    keys = {name: log.split("/")[0] for name, log in ABLATIONS}  # 本文で使う数字: {{main_12}}, {{no_tilt_12}} など
    v |= {f"{keys[n]}_{o}": pct(q["success"]) for n, e in ab for o, q in e.items()}
    v |= {f"{keys[n]}_t{o}": sec(q["time_median"]) for n, e in ab for o, q in e.items() if q["time_median"] is not None}
    first12 = lambda k: int(re.search(r"steps=(\d+) .*offset=12\.0", (Path(a.runs) / dict(ABLATIONS)[k]).read_text(encoding="utf-8"))[1])
    if "推定マップを外す" in dict(ab):  # 出題が ±12 mm に達するまでの経験の量が、提案の何倍か
        v["map_slow"] = f"{first12('推定マップを外す') / first12('すべての工夫あり (提案)'):.1f}"
    v["robust_text"], v["discussion"], v["genai"], v["curriculum"] = (a.text[k] for k in ("robust", "discussion", "genai", "curriculum"))
    for m in ORDER:
        v |= {f"in10_{m}": pct((T[f"offset|12|{m}"] <= 10).mean()), f"in30_{m}": pct(r[m]["success"]), f"t_{m}": sec(r[m]['time_median']), f"f_{m}": f"{r[m]['peak_median']:.0f}"}
        v |= {f"o{q['value']}_t_{m}": sec(q['time_median']) for q in S if q["cond"] == "offset" and q["method"] == m}
    tune = [(float((T[f"spiral_tune|{q['value']}|spiral"] <= 10).mean()), q["success"]) for q in S if q["cond"] == "spiral_tune"]
    if tune:  # らせん探索の設定を変えた確認: 最も良かった設定の成績
        v |= dict(tune_n=str(len(tune) + 1), tune_in10=pct(max(t[0] for t in tune)), tune_in30=pct(max(t[1] for t in tune)))
        v["tune_force"] = f"{max((q for q in S if q['cond'] == 'spiral_tune'), key=lambda q: q['success'])['peak_median']:.0f}"
    v["o4_in10_spiral"] = pct((T["offset|4|spiral"] <= 10).mean())
    v["reach12"] = f"{next(r['steps'] for r in L if r['offset'] >= 12) / 1e4:,.0f}"
    b = json.loads((Path(a.fig) / "behavior.json").read_text())  # make_story.py が作る、探り方の統計
    assert b["two_ok"] == b["two_n"], "本文の「すべて成功」が成り立たない"
    u = json.loads((Path(a.fig) / "tilt_use.json").read_text(encoding="utf-8"))  # tilt_use.py が作る、傾きの使い方の実験
    assert u["keep"]["success"] == 0, "本文の「1 回も挿せませんでした」が成り立たない"
    v |= dict(touch_tilt=f"{u['normal']['slide']['real'][1]:.0f}", back_time=f"{b['back_time']:.1f}", keep_n=str(u["keep"]["n"]), norm_ok=f"{u['normal']['success'] * u['normal']['n']:.0f}")
    v |= dict(two_all=str(b["two_all"]), two_n=str(b["two_n"]), two_gap=f"{b['two_gap']:.1f}",
              seat_n=str(b["n"]), seat_min=f"{b['seat_force'][0]:.0f}", seat_max=f"{b['seat_force'][1]:.0f}")
    for c in ("friction", "tilt", "clearance", "lead"):
        for m in ORDER:
            for x, p in get(c, m).items():
                v[f"{c}_{x}_{m}"] = pct(p)
    return v


def readme(path, v, ab):
    """README の結果の表と、工夫を外した比較の表を差し替える。"""
    rows = [f"| {'**' + NAMES[m] + '**' if m == 'policy' else NAMES[m]} | {v[f'in10_{m}']}% | {v[f'in30_{m}']}% | {v[f't_{m}']} 秒 | {v[f'f_{m}']} N |" for m in ORDER]
    t = "\n".join(["<!-- RESULT -->", "", f"穴のずれ ±12 mm、各 {v['ncmp']} 回の比較です。", "", "| 方式 | 10 秒以内に挿せた割合 | 30 秒以内 | 時間 (中央値) | 接触力の最大値 (中央値) |", "|---|---|---|---|---|", *rows, "", "<!-- /RESULT -->"])
    s = Path(path).read_text(encoding="utf-8")
    s = re.sub(r"<!-- RESULT -->.*?<!-- /RESULT -->", lambda m: t, s, flags=re.S)
    if len(ab) > 1:
        rows = [f"| {n} | " + " | ".join(f"{pct(e[o]['success'])}%" for o in (4, 8, 12)) + " |" for n, e in ab]
        t = "\n".join(["<!-- ABLATION -->", "", f"工夫を 1 つずつ外して、同じ量を学習し直した結果です (10 秒以内に挿せた割合、各 {ab[0][1][12]['n']:,} 回)。", "",
                       "| 学習のさせ方 | 穴のずれ ±4 mm | ±8 mm | ±12 mm |", "|---|---|---|---|", *rows, "", "<!-- /ABLATION -->"])
        s = re.sub(r"<!-- ABLATION -->.*?<!-- /ABLATION -->", lambda m: t, s, flags=re.S)
    Path(path).write_text(s, encoding="utf-8", newline="\n")


def fill(html, v):
    for _ in range(2):  # 文章の中の数字も置き換える
        html = re.sub(r"\{\{([\w.]+)\}\}", lambda m: str(v[m[1]]), html)
    return html


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", default="(アカウント名)")
    ap.add_argument("--repo", default="(GitHub の URL)")
    ap.add_argument("--video", default="(YouTube の URL)")
    ap.add_argument("--compare", default="runs/compare")
    ap.add_argument("--log", default="runs/main/log.json")
    ap.add_argument("--runs", default="runs", help="工夫を外した比較の学習ログがある場所")
    ap.add_argument("--tilt", default="runs/tilt.json")
    ap.add_argument("--fig", default="docs/figures")
    ap.add_argument("--text", default="docs/report_text.json")
    ap.add_argument("--readme", help="結果の表を差し替える README")
    ap.add_argument("--out", default="docs/report.pdf")
    a = ap.parse_args()
    a.text = json.loads(Path(a.text).read_text(encoding="utf-8"))
    v = values(a) | dict(account=a.account, repo=a.repo, video=a.video, fig=Path(a.fig).resolve().as_uri())
    if a.readme:
        readme(a.readme, v, ablations(a.runs))
    html = fill((ROOT / "docs/report_template.html").read_text(encoding="utf-8"), v)
    exe = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("chromium") or shutil.which("google-chrome")
    out = Path(a.out).resolve()
    with tempfile.TemporaryDirectory() as d:
        page = Path(d) / "report.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files", f"--user-data-dir={d}/profile",
                        f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=120)
    print(out.name, f"{out.stat().st_size / 1e6:.1f} MB")
