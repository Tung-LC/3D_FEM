"""CAD 座標 ↔ 本程式的模型座標。

模型座標（fem3d.quick、prepare 使用）：X = 左右（右半邊 x ≥ 0，對稱面 x = 0）、Y = 上、Z = 前後。
CAD 的 X 一定是左右；上方向可能是 Y 或 Z；對稱面不一定在 x = 0。

自動判斷（detect_frame）：
    上方向：Y、Z 中範圍較大的那個（頭戴前後寬度通常 < 50 mm，高度 > 100 mm）
    對稱面：頭頂（最高點）在中間 → 完整頭戴，x0 = (xmin + xmax)/2；
            頭頂在 xmin → 只有右半邊，x0 = xmin
這只是預設值，介面上都可以改。

轉換：
    up = "y"：模型 (x − x0, y, z)
    up = "z"：模型 (x − x0, z, −y)   （和 fem3d.meshfile.load_tet_mesh(up="z") 相同）
    轉軸在左邊（x < x0）時取絕對值，換到右邊。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CadFrame:
    up: str = "y"        # CAD 的上方向軸："y" 或 "z"
    x0: float = 0.0      # CAD 中對稱面的 x
    half: bool = False   # STEP 只有右半邊

    def to_model(self, p):
        """CAD 點 (..., 3) → 模型座標 (..., 3)。"""
        p = np.asarray(p, float)
        x = np.abs(p[..., 0] - self.x0)
        if self.up == "y":
            return np.stack([x, p[..., 1], p[..., 2]], axis=-1)
        return np.stack([x, p[..., 2], -p[..., 1]], axis=-1)

    def to_cad(self, q, z_mid=0.0):
        """模型點 (x, y[, z]) → CAD 座標（右邊）。z 沒給時用前後中間 z_mid。"""
        q = np.asarray(q, float)
        x = q[..., 0] + self.x0
        z = q[..., 2] if q.shape[-1] > 2 else np.full(q.shape[:-1], z_mid)
        if self.up == "y":
            return np.stack([x, q[..., 1], z], axis=-1)
        return np.stack([x, -z, q[..., 1]], axis=-1)

    def up_index(self):
        return 1 if self.up == "y" else 2


def detect_frame(points):
    """CAD 座標的點（例如 STEP 表面網格的節點）→ CadFrame。

    上方向：Y、Z 中範圍較大的那個。
    半邊或完整：看「最高點」在哪裡 —— 頭頂在對稱面上。
        最高點靠近 xmin → 只有右半邊，x0 = xmin
        最高點在中間    → 完整頭戴，x0 = (xmin + xmax)/2
        最高點靠近 xmax → 只有左半邊：不支援（請給右半邊或完整頭戴）
    """
    P = np.asarray(points, float)
    lo, hi = P.min(0), P.max(0)
    up = "y" if (hi[1] - lo[1]) >= (hi[2] - lo[2]) else "z"
    iu = 1 if up == "y" else 2
    top = P[P[:, iu] >= hi[iu] - 0.02 * (hi[iu] - lo[iu]), 0].mean()
    width = hi[0] - lo[0]
    if top - lo[0] < 0.15 * width:
        return CadFrame(up, lo[0], True)
    if hi[0] - top < 0.15 * width:
        raise ValueError("看起來只有左半邊（頭頂在 x 最大處）：請給右半邊或完整頭戴")
    return CadFrame(up, 0.5 * (lo[0] + hi[0]), False)
