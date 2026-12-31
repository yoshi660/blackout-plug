"""予備実験: プラグを傾けて壁をなぞると、どの高さの穴まで刃が引っかかるか (CPU で約 1 分)。"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_warp import sweep  # noqa: E402

PITCH = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
DZ = np.arange(-10, 10.01, 1.0)


def one(p):
    torch.set_num_threads(1)
    tr = sweep("cpu", (p,), DZ)[-1, 0]
    return dict(pitch=p, dz=DZ.tolist(), caught=(np.abs(tr[:, 1]) < 1.5).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/tilt.json")
    out = Path(ap.parse_args().out)
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one, PITCH))
    for r in res:
        print(f"傾き {r['pitch']:4.0f} 度: " + "".join("o" if c else "." for c in r["caught"]), f"{sum(r['caught'])} / {len(DZ)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
