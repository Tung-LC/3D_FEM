"""頭戴實體的外表面：從 Tet10 網格取出、簡化，並依梁的結果畫出「變形後的實體」。

=============================================================================
做法
=============================================================================
1. 外表面：四面體的面只被一個四面體用到 → 外表面三角形（只用 4 個角點）
2. 簡化（給畫圖用）：頂點分群（vertex clustering）
       把空間切成邊長 h 的格子，同一格的頂點合成一點（取平均），
       退化（兩點以上同一格）的三角形刪掉。h 從小往大試，直到三角形數 ≤ 上限
3. 對應到梁：每個表面點在 X–Y 平面投影到「初始」頭戴折線，記下
       所在線段 k、線段參數 t（0～1）、偏移 d = 點 − 折線上的投影點（3D）
   超過頭戴末端的點（滑塊等剛體部分）投影在末端（t = 1），偏移包含沿切線的分量
4. 變形：梁算完後，每個節點有位置 x 與繞 Z 的轉角 θ
       點的新位置 = x(k, t) + Rz(θ(k, t)) · d          （x、θ 在線段內線性內插）
   即斷面跟著中心線平移、轉動；ㄇ 斷面本身的捲曲不會畫出來（已經算在夾持力裡）
5. 左右鏡射成完整頭戴；可輸出 STL

座標：X 左右、Y 上、Z 前後（和 fem3d.quick 相同）。
=============================================================================
"""
from __future__ import annotations

import numpy as np

_FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def boundary_triangles(conn):
    """四面體（只看前 4 個角點）的外表面三角形 (m, 3)。"""
    c = np.asarray(conn)[:, :4]
    tri = np.concatenate([c[:, list(f)] for f in _FACES])
    key = np.sort(tri, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return tri[cnt[inv.ravel()] == 1]


def compact(X, tri):
    """只保留三角形用到的點。"""
    used, inv = np.unique(tri, return_inverse=True)
    return X[used], inv.reshape(tri.shape)


def decimate(X, tri, max_tri=30000):
    """頂點分群簡化到 ≤ max_tri 個三角形（只給畫圖用，不保證流形）。"""
    if len(tri) <= max_tri:
        return compact(X, tri)
    diag = np.linalg.norm(np.ptp(X, axis=0))
    h = diag / 400
    while True:
        cell = np.floor((X - X.min(0)) / h).astype(np.int64)
        _, lab = np.unique(cell, axis=0, return_inverse=True)
        lab = lab.ravel()
        n = lab.max() + 1
        Xc = np.zeros((n, 3))
        np.add.at(Xc, lab, X)
        Xc /= np.bincount(lab, minlength=n)[:, None]
        t = lab[tri]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        t = t[ok]
        t = t[np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]]
        if len(t) <= max_tri:
            return compact(Xc, t)
        h *= 1.3


def save_surface(path, X, conn, max_tri=30000):
    """網格 → 外表面（簡化後）存成 .npz（xyz、tri）。回傳三角形數。"""
    Xs, tri = decimate(X, boundary_triangles(conn), max_tri)
    np.savez_compressed(path, xyz=Xs.astype(np.float32), tri=tri.astype(np.int32))
    return len(tri)


def load_surface(path):
    d = np.load(path)
    return d["xyz"].astype(float), d["tri"].astype(int)


class SurfaceMap:
    """表面點對應到初始頭戴折線 band0 (nb, 3)。"""

    def __init__(self, xyz, band0):
        self.xyz = np.asarray(xyz, float)
        P = np.asarray(band0, float)
        q = self.xyz[:, :2]
        seg = np.diff(P[:, :2], axis=0)
        L2 = (seg ** 2).sum(1)
        best = np.full(len(q), np.inf)
        k_ = np.zeros(len(q), int)
        t_ = np.zeros(len(q))
        for k in range(len(seg)):
            t = np.clip(((q - P[k, :2]) @ seg[k]) / L2[k], 0, 1)
            d = np.linalg.norm(q - (P[k, :2] + t[:, None] * seg[k]), axis=1)
            m = d < best
            best[m], k_[m], t_[m] = d[m], k, t[m]
        self.k, self.t = k_, t_
        r0 = P[k_] + t_[:, None] * (P[k_ + 1] - P[k_])
        self.d = self.xyz - r0

    def deform(self, band, theta):
        """band (nb, 3) 變形後節點座標、theta (nb,) 繞 Z 轉角 → 表面點新座標。"""
        k, t = self.k, self.t[:, None]
        r = band[k] + t * (band[k + 1] - band[k])
        th = (1 - self.t) * theta[k] + self.t * theta[k + 1]
        c, s = np.cos(th), np.sin(th)
        d = self.d
        return np.column_stack([r[:, 0] + c * d[:, 0] - s * d[:, 1],
                                r[:, 1] + s * d[:, 0] + c * d[:, 1],
                                r[:, 2] + d[:, 2]])


def mirror(xyz, tri):
    """右半邊 → 完整頭戴（x → −x，三角形反向以維持法向朝外）。"""
    n = len(xyz)
    return np.vstack([xyz, xyz * [-1, 1, 1]]), np.vstack([tri, tri[:, ::-1] + n])


def write_stl(path, xyz, tri, name="headband"):
    """二進位 STL（mm）。"""
    v = xyz[tri].astype(np.float32)
    nrm = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, v
    with open(path, "wb") as f:
        f.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(rec.tobytes())
