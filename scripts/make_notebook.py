"""Colab 用ノート notebooks/train_colab.ipynb を作る。

リポジトリの学習用コードを ZIP にして埋め込むので、ノート 1 つをアップロードするだけで動く。
メッシュと、画面・図のためのコードは、学習に不要なので含めない (約 30 KB)。
"""

import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["train.py", "train_belief.py", "scripts/check_warp.py", "scripts/compare.py", "assets/panda/panda.xml", "assets/panda/LICENSE",
         *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "blackout_plug").glob("*.py") if p.name not in ("film.py", "hud.py"))]


def payload() -> str:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.writestr(zipfile.ZipInfo(f, (2026, 1, 1, 0, 0, 0)), (ROOT / f).read_bytes(), zipfile.ZIP_DEFLATED)
    return "\n".join(textwrap.wrap(base64.b64encode(b.getvalue()).decode(), 120))


SAVE = '''def save():
    """結果を ZIP にまとめて、手元の PC にダウンロードする。"""
    from google.colab import files
    !zip -q -r result.zip runs && ls -la result.zip
    files.download("result.zip")'''


def cell(kind, src):
    src = textwrap.dedent(src).strip("\n")
    c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True))
    return c | (dict(execution_count=None, outputs=[]) if kind == "code" else {})


def main():
    cells = [
        cell("markdown", """
            # 停電コンセント: 手探りでプラグを挿すロボットの学習
            ランタイムのタイプを **GPU** にして、上から順に実行します。
            1. 準備 → 2. 物理の確認と速度の計測 → 3. 学習 → 4. 学習曲線 → 5. 方式の比較 → 6. 工夫を外した比較

            T4 での目安: 3 が約 30 分、5 が約 30 分、6 が約 90 分です。
            Colab のファイルは、接続が切れるとしばらくして消えます。そのため 3・5・6 の終わりに、結果 (result.zip) を自動でダウンロードします。
        """),
        cell("code", """
            #@title 1. 準備 (GPU の確認とライブラリの導入)
            !nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
            !pip -q install mujoco==4.2.0 mujoco-warp==4.2.0
            import torch, mujoco, warp as wp
            print("torch", torch.__version__, "| mujoco", mujoco.__version__, "| warp", wp.__version__, "| GPU", torch.cuda.is_available())
        """),
        cell("code", '#@title コードの展開\nimport base64, io, zipfile\nDATA = """\n' + payload()
             + '\n"""\nzipfile.ZipFile(io.BytesIO(base64.b64decode(DATA))).extractall("/content/blackout-plug")\n%cd /content/blackout-plug\n!ls\n\n' + SAVE),
        cell("code", "#@title 2. 物理が CPU 版と一致するかの確認と、速度の計測\n!python scripts/check_warp.py"),
        cell("code", """
            #@title 3. 学習 (途中で止まっても runs/main/last.pt から再開できる)
            ENVS = 4096 #@param {type:"integer"}
            ITERS = 600 #@param {type:"integer"}
            MINUTES = 150 #@param {type:"number"}
            import os
            RESUME = "--resume runs/main/last.pt" if os.path.exists("runs/main/last.pt") else ""
            !mkdir -p runs/main
            !python train.py --sim warp --envs {ENVS} --iters {ITERS} --minutes {MINUTES} --eval 4096 {RESUME} --out runs/main 2>&1 | tee -a runs/main/train_log.txt
            save()
        """),
        cell("code", """
            #@title 4. 学習曲線
            import json, matplotlib.pyplot as plt
            L = json.load(open("runs/main/log.json"))
            fig, ax = plt.subplots(1, 4, figsize=(18, 3.5))
            for a, k, t in zip(ax, ("succ", "offset", "t_ok", "est_err"), ("success rate", "hole offset range [mm]", "time to insert [s]", "belief error at end [mm]")):
                a.plot([r["steps"] / 1e6 for r in L], [r[k] for r in L]); a.set_title(t); a.set_xlabel("M steps"); a.grid(alpha=.3)
            plt.show()
        """),
        cell("code", """
            #@title 5. 方式の比較 (らせん探索 / 傾けてなぞる / なぞる + 推定AI / 強化学習) と、条件を変えた評価
            !mkdir -p runs/belief runs/compare
            !python train_belief.py --sim warp --envs 4096 --iters 150 --eval 4096 --out runs/belief 2>&1 | tee runs/belief/log.txt
            !python scripts/compare.py --envs 2048 --out runs/compare 2>&1 | tee runs/compare/log.txt
            save()
        """),
        cell("code", """
            #@title 6. 工夫を外した比較 (傾ける動きなし / 推定マップなし / 難しさの自動調整なし)
            !mkdir -p runs/no_tilt runs/no_belief runs/no_curr
            !python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --no-tilt --out runs/no_tilt 2>&1 | tee runs/no_tilt/log.txt
            !python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --no-belief --out runs/no_belief 2>&1 | tee runs/no_belief/log.txt
            !python train.py --sim warp --envs 4096 --iters 600 --eval 4096 --offset-start 0.012 --out runs/no_curr 2>&1 | tee runs/no_curr/log.txt
            save()
        """),
        cell("code", """
            #@title 7. もう一度ダウンロードしたいとき
            save()
        """),
    ]
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
        accelerator="GPU", colab=dict(provenance=[], gpuType="T4"),
        kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")))
    out = ROOT / "notebooks" / "train_colab.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e3:.0f} KB,", len(FILES), "files embedded")


if __name__ == "__main__":
    main()
