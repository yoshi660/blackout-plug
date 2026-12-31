"""多数の環境を同時に進めるシミュレータの薄い層。

CpuSim  : 通常の MuJoCo。動作確認・評価・実行画面に使う
WarpSim : MuJoCo Warp (NVIDIA GPU)。Colab での学習に使う

どちらも同じ名前の torch テンソルを公開するので、制御・環境・学習のコードは共通。
運動学の値 (xanchor など) は MuJoCo の mj_step と同じく 1 ステップ前のものになる。
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import torch

from .control import quat_mat

CONTACT_GEOMS = ("housing", "blade_l", "blade_r", "o_center", "o_left", "o_right", "o_top", "o_bottom")


def make_bank(xml: str, q: np.ndarray, device="cpu") -> dict[str, torch.Tensor]:
    """初期姿勢ごとの運動学量を先に計算しておく。リセット時はこれを書き込むだけで済む。"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.mocap_pos[:] = [5.0, 0.0, 0.0]  # 接触しない場所へ退避
    sid = m.site("tip").id
    keys = ("q", "xanchor", "xaxis", "tip_pos", "tip_mat", "bias", "sensor")
    out = {k: [] for k in keys}
    for qi in q:
        d.qpos[:] = qi
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        d.ctrl[:] = d.qfrc_bias  # 重力を打ち消して静止した状態のセンサ値を得る
        mujoco.mj_forward(m, d)
        for k, v in zip(keys, (qi, d.xanchor, d.xaxis, d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3),
                               d.qfrc_bias, d.sensordata)):
            out[k].append(np.array(v, dtype=np.float32))
    return {k: torch.as_tensor(np.stack(v), device=device) for k, v in out.items()}


class CpuSim:
    device = torch.device("cpu")

    def __init__(self, xml: str, nworld: int):
        base = mujoco.MjModel.from_xml_string(xml)
        self.nworld, self.dt, self.model = nworld, base.opt.timestep, base
        self.models = [copy.copy(base) for _ in range(nworld)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self._sid = base.site("tip").id
        self._gid = [base.geom(n).id for n in CONTACT_GEOMS]
        z = lambda *s: torch.zeros(nworld, *s)
        self.qpos, self.qvel, self.ctrl, self.bias = z(7), z(7), z(7), z(7)
        self.xanchor, self.xaxis = z(7, 3), z(7, 3)
        self.tip_pos, self.tip_mat, self.sensor = z(3), z(3, 3), z(6)
        self._np = {k: getattr(self, k).numpy() for k in
                    ("qpos", "qvel", "ctrl", "bias", "xanchor", "xaxis", "tip_pos", "tip_mat", "sensor")}

    def _read(self, i: int):
        d, n = self.datas[i], self._np
        n["qpos"][i], n["qvel"][i], n["bias"][i] = d.qpos, d.qvel, d.qfrc_bias
        n["xanchor"][i], n["xaxis"][i] = d.xanchor, d.xaxis
        n["tip_pos"][i], n["tip_mat"][i] = d.site_xpos[self._sid], d.site_xmat[self._sid].reshape(3, 3)
        n["sensor"][i] = d.sensordata

    def step(self):
        for i, (m, d) in enumerate(zip(self.models, self.datas)):
            d.ctrl[:] = self._np["ctrl"][i]
            mujoco.mj_step(m, d)
            self._read(i)

    def reset(self, idx, bank, b, outlet_pos, outlet_quat, friction):
        for j, i in enumerate(idx.tolist()):
            m, d = self.models[i], self.datas[i]
            mujoco.mj_resetData(m, d)
            m.geom_friction[self._gid, 0] = float(friction[j])
            d.qpos[:] = bank["q"][b[j]].numpy()
            d.mocap_pos[0], d.mocap_quat[0] = outlet_pos[j].numpy(), outlet_quat[j].numpy()
            d.ctrl[:] = bank["bias"][b[j]].numpy()
            mujoco.mj_forward(m, d)
            self._read(i)


class WarpSim:
    def __init__(self, xml: str, nworld: int, nconmax: int = 24, njmax: int = 96, device: str = "cuda:0"):
        import mujoco_warp as mjw
        import warp as wp

        wp.config.quiet = True
        wp.init()
        self._wp, self.device = wp, torch.device(device)
        wp.set_device(device)
        # Warp と PyTorch の GPU 命令の順序を保証するため、同じストリームに載せる
        self._stream = wp.stream_to_torch(wp.get_stream(device))
        torch.cuda.set_stream(self._stream)

        mjm = mujoco.MjModel.from_xml_string(xml)
        self.nworld, self.dt, self.model = nworld, mjm.opt.timestep, mjm
        self.m = mjw.put_model(mjm, batch_sizes={"geom_friction": nworld})
        self.d = mjw.make_data(mjm, nworld=nworld, nconmax=nconmax, njmax=njmax)
        t, d, sid = wp.to_torch, self.d, mjm.site("tip").id
        self.qpos, self.qvel, self.ctrl, self.bias = t(d.qpos), t(d.qvel), t(d.ctrl), t(d.qfrc_bias)
        self.xanchor, self.xaxis = t(d.xanchor), t(d.xaxis)
        self.tip_pos, self._tquat = t(d.site_xpos)[:, sid], t(d.site_xquat)[:, sid]
        self.tip_mat = quat_mat(self._tquat).clone()
        self.sensor = t(d.sensordata)
        self._warm, self._mpos, self._mquat = t(d.qacc_warmstart), t(d.mocap_pos), t(d.mocap_quat)
        self._gid = torch.tensor([mjm.geom(n).id for n in CONTACT_GEOMS], device=self.device)
        self._fric = t(self.m.geom_friction)
        with wp.ScopedCapture() as cap:
            mjw.step(self.m, self.d)
        self._graph = cap.graph

    def step(self):
        self._wp.capture_launch(self._graph)
        self.tip_mat = quat_mat(self._tquat)

    def reset(self, idx, bank, b, outlet_pos, outlet_quat, friction):
        self.qpos[idx], self.qvel[idx], self._warm[idx] = bank["q"][b], 0.0, 0.0
        self.ctrl[idx] = bank["bias"][b]
        self._mpos[idx, 0], self._mquat[idx, 0] = outlet_pos, outlet_quat
        self._fric[idx[:, None], self._gid[None], 0] = friction[:, None]
        for k in ("xanchor", "xaxis", "tip_pos", "tip_mat", "bias", "sensor"):
            getattr(self, k)[idx] = bank[k][b]
