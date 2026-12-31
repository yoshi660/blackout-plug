"""README 用の動く画像 (GIF) を、実行画面の録画の最初の 1 回から作る。

  python scripts/make_gif.py --src runs/video/play.mp4 --out docs/demo.gif
"""

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/video/play.mp4")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--start", type=float, default=0.6)
    ap.add_argument("--seconds", type=float, default=9.8)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--colors", type=int, default=240)
    a = ap.parse_args()
    f = f"fps={a.fps},scale={a.width}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors={a.colors}:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-threads", "2", "-ss", str(a.start), "-t", str(a.seconds), "-i", a.src, "-filter_complex", f, "-map_metadata", "-1", a.out], check=True)
    print(a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB")
