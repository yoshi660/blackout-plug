"""play.py を実行した画面を録画して、mp4 にする (Windows 11 用)。提出した動画はこれで作った。

  python scripts/record_play.py --out runs/video/play.mp4

ターミナルと MuJoCo の窓を画面に並べ、その窓の中身だけを取り込む。ほかの窓や通知は写らない。
録画のあいだは、窓を閉じたり最小化したりしないこと。
"""

import argparse
import ctypes
import os
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
FPS, W, H, GAP = 30, 1920, 1080, 6
TITLE = "blackout-plug"
#            窓の題名            x, y, 幅, 高さ (動画の中での位置)
LAYOUT = {TITLE: (0, 0, 716, 474), "MuJoCo : closeup": (0, 480, 716, 600), "MuJoCo : room": (722, 0, 1198, 1080)}
U = ctypes.WinDLL("user32", use_last_error=True)


def set_font(name="BIZ UDゴシック", size=17, cols=56, rows=17):
    """いまのコンソールの文字と大きさを決める (この窓だけに効く)。size は表示倍率 100% のときの高さ。"""
    class Font(ctypes.Structure):
        _fields_ = [("cb", wintypes.ULONG), ("n", wintypes.DWORD), ("size", wintypes._COORD), ("family", wintypes.UINT), ("weight", wintypes.UINT), ("face", wintypes.WCHAR * 32)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetStdHandle.restype = wintypes.HANDLE
    h = wintypes.HANDLE(k.GetStdHandle(-11))
    f = Font(ctypes.sizeof(Font), 0, wintypes._COORD(0, size), 54, 400, name)
    k.SetCurrentConsoleFontEx(h, False, ctypes.byref(f))
    os.system(f"mode con cols={cols} lines={rows}")


def find(title):
    """題名が title で始まる、見えている窓。"""
    out = []

    def each(h, _):
        b = ctypes.create_unicode_buffer(200)
        U.GetWindowTextW(h, b, 200)
        if U.IsWindowVisible(h) and b.value.startswith(title):
            out.append(h)
        return True

    U.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(each), 0)
    return out[0] if out else None


def place(h, x, y, w, hh):
    """見えている枠が (x, y, w, hh) になるように窓を動かす。"""
    a, b = wintypes.RECT(), wintypes.RECT()
    U.GetWindowRect(wintypes.HWND(h), ctypes.byref(a))
    ctypes.WinDLL("dwmapi").DwmGetWindowAttribute(wintypes.HWND(h), 9, ctypes.byref(b), ctypes.sizeof(b))
    dl, dt, dr, db = b.left - a.left, b.top - a.top, a.right - b.right, a.bottom - b.bottom
    U.SetWindowPos(wintypes.HWND(h), None, x - dl, y - dt, w + dl + dr, hh + dt + db, 0x0014)  # 重なりの順と入力先は変えない


def grab(h, path, t0):
    """1 つの窓を録画し続ける。コマには、t0 (UNIX 時刻) からの実際の経過時間を付ける。"""
    f = f"gfxcapture=hwnd={h}:capture_cursor=0:capture_border=1:max_framerate={FPS},settb=1/1000,setpts='(RTCTIME/1000-{t0 * 1000:.0f})',hwdownload,format=bgra,crop='iw-mod(iw,2)':'ih-mod(ih,2)':0:0"
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-copyts", "-filter_complex", f, "-fps_mode", "passthrough", "-enc_time_base", "1:1000",
                             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", "yuv444p", str(path)], stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def join(parts, start, end, out):
    """窓ごとの録画を、画面と同じ位置に並べて 1 本の mp4 にする。速さは変えない。"""
    f, last, src = [f"color=c=0x20242c:s={W}x{H}:r={FPS}:d={end - start:.3f}[b0]"], "b0", []
    for i, (k, p) in enumerate(parts.items()):
        x, y, w, h = LAYOUT[k]
        src += ["-copyts", "-i", str(p)]
        f += [f"[{i}:v]crop='min(iw,{w})':'min(ih,{h})':0:0,fps={FPS}:start_time=0,trim=start={start:.3f},setpts=PTS-{start:.3f}/TB[w{i}]", f"[{last}][w{i}]overlay={x}:{y}:eof_action=repeat[b{i + 1}]"]
        last = f"b{i + 1}"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *src, "-filter_complex", ";".join(f), "-map", f"[{last}]", "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1", str(out)], check=True)
    print(out.name, f"{end - start:.1f} 秒, {out.stat().st_size / 1e6:.1f} MB")


def main(a):
    ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
    py = Path(sys.executable)
    bat = Path(tempfile.mkdtemp()) / "run.cmd"
    bat.write_text("\r\n".join([
        "@echo off", "chcp 65001 > nul", f'cd /d "{ROOT}"', f'set "PATH={py.parent};%PATH%"', "set PYTHONUTF8=1", "set PYTHONDONTWRITEBYTECODE=1",
        "python scripts\\record_play.py --font", f"title {TITLE}", "prompt $G$S", "cls", "echo on",
        " ".join(["python scripts/play.py", *a.args])]) + "\r\n", encoding="utf-8")
    con = subprocess.Popen(["conhost.exe", "cmd.exe", "/c", str(bat)])
    hs, t0 = {}, time.time()
    while len(hs) < len(LAYOUT):
        for k in LAYOUT:
            if k not in hs and (h := find(k)):
                place(h, *LAYOUT[k])
                hs[k] = h
        assert time.time() - t0 < 90 and con.poll() is None, "窓が開かない"
        time.sleep(0.05)
    opened = time.time()
    time.sleep(0.5)  # 窓の大きさが落ち着くのを待つ
    a.out.parent.mkdir(parents=True, exist_ok=True)
    parts = {k: a.out.with_suffix(f".{i}.mkv") for i, k in enumerate(hs)}
    ff = [grab(h, parts[k], opened) for k, h in hs.items()]
    while find("MuJoCo : room") and con.poll() is None:
        time.sleep(0.02)
    closed = time.time()
    for p in ff:
        try:
            err = p.communicate("q", timeout=15)[1]
        except subprocess.TimeoutExpired:
            p.kill()
            err = p.communicate()[1]
        if err.strip():
            print(err.strip()[-300:])
    con.wait()
    print(f"窓が開いた時刻 {opened:.3f}")
    join(parts, a.wait - a.lead, closed - opened - 0.3, a.out)  # 動き出す少し前から、窓が閉じる直前まで


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/video/play.mp4"))
    ap.add_argument("--wait", type=float, default=6.0, help="play.py が動き始めるまでの秒数 (play.py の既定値と同じにする)")
    ap.add_argument("--lead", type=float, default=0.8, help="動き始める何秒前から残すか")
    ap.add_argument("--font", action="store_true", help=argparse.SUPPRESS)
    a, a.args = ap.parse_known_args()  # 残りは play.py にそのまま渡す
    set_font() if a.font else main(a)
