"""從頭戴的四面體網格抽出中心線與各站斷面性質（給梁模型用）。

=============================================================================
做法（頭戴在 X–Y 平面，Z = 前後寬度方向）
=============================================================================
每個四面體用 4 個角點計算（直邊四面體的精確積分；先以邊中點細分到 ≤ ds/4，
讓每站分到的體積不會因為「整顆元素歸到某一站」而跳動）：
    體積 V、形心 c、二次矩 M = ∫(x − c)(x − c)ᵀ dV
        ∫x xᵀ dV = V/20 [Σ xi xiᵀ + (Σ xi)(Σ xi)ᵀ]，再扣掉 V c cᵀ

1. 初始中心線：以擬合圓的圓心為中心，依角度分組，各組體積加權形心連成折線
2. 每個（細分後）元素的形心在 X–Y 平面內投影到折線，得到弧長 s 與切線 t
3. 以 ds 為間隔分站；每站：
       A      = ΣV / ds
       形心   = Σ V c / ΣV
       I_bend = [Σ V (d·n)² + Σ nᵀ M n] / ds      n = 平面內法向（撐開方向彎曲）
       I_lat  = 同上，用 Z 方向
       c      = 角點到形心在 n 方向的最大距離（算應力用）
4. 用新的各站形心重做 2–3 一次
5. 平滑：中心線座標做 5 點移動平均 smooth 次（肋、開孔會讓各站形心跳動，
   曲率 φ(κ) 對雜訊很敏感）

限制：忽略曲率對面積的修正（約 厚度/半徑，幾 %）；中心線需大致為單調的弧（頭戴適用）。
=============================================================================
"""
from __future__ import annotations

import numpy as np


def subdivide(P):
    """每個直邊四面體（角點 (n,4,3)）以邊中點切成 8 個（體積、二次矩總和不變，只是取樣更細）。"""
    m = lambda i, j: 0.5 * (P[:, i] + P[:, j])  # noqa: E731
    c0, c1, c2, c3 = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    m01, m02, m03, m12, m13, m23 = m(0, 1), m(0, 2), m(0, 3), m(1, 2), m(1, 3), m(2, 3)
    subs = [(c0, m01, m02, m03), (m01, c1, m12, m13), (m02, m12, c2, m23), (m03, m13, m23, c3),
            (m01, m02, m03, m13), (m01, m02, m12, m13), (m02, m03, m13, m23), (m02, m12, m13, m23)]
    return np.concatenate([np.stack(t, axis=1) for t in subs])


def element_moments(X, conn, max_size=None):
    """回傳 V, 形心 c, 二次矩 M, 角點 P。max_size：細分到最長邊 ≤ max_size。"""
    P = X[conn[:, :4]]
    if max_size:
        edge = lambda Q: np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1).mean()  # noqa: E731
        while edge(P) > max_size and len(P) < 4e6:
            P = subdivide(P)
    return corner_moments(P)


def corner_moments(P):
    V = np.abs(np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]),
                         P[:, 3] - P[:, 0])) / 6
    S = P.sum(1)
    c = S / 4
    M = V[:, None, None] / 20 * (np.einsum("eki,ekj->eij", P, P) + np.einsum("ei,ej->eij", S, S)) \
        - V[:, None, None] * np.einsum("ei,ej->eij", c, c)
    return V, c, M, P


def project(Pl, q):
    """點 q 投影到折線 Pl：回傳 (弧長 s, 單位切線 T)。"""
    seg = np.diff(Pl, axis=0)
    L = np.linalg.norm(seg, axis=1)
    s0 = np.r_[0, np.cumsum(L)]
    best = np.full(len(q), np.inf)
    s = np.zeros(len(q))
    T = np.zeros((len(q), 3))
    for k in range(len(seg)):
        t = np.clip(((q - Pl[k]) @ seg[k]) / L[k] ** 2, 0, 1)
        d = np.linalg.norm(q - (Pl[k] + t[:, None] * seg[k]), axis=1)
        m = d < best
        best[m] = d[m]
        s[m] = s0[k] + t[m] * L[k]
        T[m] = seg[k] / L[k]
    return s, T


def smooth_polyline(P, passes=2):
    """5 點移動平均（端點兩點保留）。"""
    P = np.array(P, float)
    for _ in range(passes):
        if len(P) > 4:
            P[2:-2] = sum(P[i:len(P) - 4 + i] for i in range(5)) / 5
    return P


def centerline_from_mesh(X, conn, ds=3.0, smooth=2):
    """回傳 dict：points (n,3)（z = 0）、A、I_bend、I_lat、c（各 (n,)）。從頭頂往末端排列。"""
    V, c, M, P = element_moments(X, conn, max_size=ds / 4)
    xy = c[:, :2]
    A_ = np.column_stack([2 * xy, np.ones(len(xy))])
    cen = np.linalg.lstsq(A_, (xy ** 2).sum(1), rcond=None)[0][:2]
    ang = np.arctan2(xy[:, 0] - cen[0], xy[:, 1] - cen[1])
    edges = np.linspace(ang.min(), ang.max(), 60)
    Pl = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ang >= a) & (ang < b)
        if m.sum():
            Pl.append((V[m, None] * c[m]).sum(0) / V[m].sum())
    Pl = np.array(Pl)
    if Pl[0, 0] > Pl[-1, 0]:                          # 從頭頂（x 小）開始
        Pl = Pl[::-1]
    flat = np.array([1.0, 1.0, 0.0])                  # 投影只看 X–Y 平面
    for _ in range(2):
        s, T = project(Pl * flat, c * flat)
        nb = int(np.ceil(s.max() / ds))
        be = np.linspace(0, s.max() + 1e-9, nb + 1)
        dsb = be[1] - be[0]
        out = []
        for a, b in zip(be[:-1], be[1:]):
            m = (s >= a) & (s < b)
            if m.sum() < 5:
                continue
            Vm = V[m]
            cm = (Vm[:, None] * c[m]).sum(0) / Vm.sum()
            t = (Vm[:, None] * T[m]).sum(0)
            t[2] = 0
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0], 0.0])
            bz = np.array([0, 0, 1.0])
            d = c[m] - cm
            Ib = ((Vm * (d @ n) ** 2).sum() + np.einsum("i,eij,j->", n, M[m], n)) / dsb
            Il = ((Vm * (d @ bz) ** 2).sum() + np.einsum("i,eij,j->", bz, M[m], bz)) / dsb
            cc = np.abs((P[m] - cm) @ n).max()
            out.append(np.r_[cm, Vm.sum() / dsb, Ib, Il, cc])
        out = np.array(out)
        Pl = out[:, :3]
    pts = smooth_polyline(out[:, :3], smooth)
    pts[:, 2] = 0.0
    return dict(points=pts, A=out[:, 3], I_bend=out[:, 4], I_lat=out[:, 5], c=out[:, 6])


def write_csv(path, sec):
    with open(path, "w", encoding="utf-8") as f:
        f.write("x,y,A,I_bend,I_lat,c\n")
        for p, a, ib, il, c in zip(sec["points"], sec["A"], sec["I_bend"], sec["I_lat"], sec["c"]):
            f.write(f"{p[0]:.4f},{p[1]:.4f},{a:.4f},{ib:.4f},{il:.3f},{c:.4f}\n")
