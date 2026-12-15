"""斷面變形（翼板捲曲）隨曲率變化的梁：φ(κ) = 1 / (1 + C κ²)。

=============================================================================
物理
=============================================================================
ㄇ、工 這類開口薄壁斷面沿「彎曲」的中心線走時，翼板的軸向應力 σ 會產生指向曲率中心的
橫向分力 q = σ t κ（κ = 中心線曲率），把翼板/腹板往內拉，斷面變形，有效 I 變小
（Bleich 曲翼板問題）。這個折減取決於「目前的曲率」：
    - 直的梁（κ = 0）不會捲曲 → φ = 1
    - 頭戴撐開時越來越直（κ 變小）→ 折減變少 → φ 往 1 回升（勁度變硬）
Bleich 的解中，損失量和 (b²κ/t)² 成正比，所以取
    φ(κ) = 1 / (1 + C κ²)，C 只和斷面形狀有關（C ∝ b⁴/t²）。
C 由「初始幾何」的線性實體分析校正一次（fem3d.calibrate），大變形時 φ 自動隨曲率改變。

驗證（LS-DYNA，無 Frame 的頭戴）：固定 φ 時有效 φ 從 0.32 漲到約 0.6 都抓不到；
φ(κ) 模型見 docs/快速夾持力流程.md。

=============================================================================
元素內的做法（共旋轉梁，平面內彎曲 = 繞局部 y 軸）
=============================================================================
兩端相對弦的轉角 θ1、θ2 分成
    對稱部分 a = (θ1 + θ2)/2       （彎矩沿元素的變化，和剪力有關）
    反對稱部分 b = θ2 − θ1 = Δκ·L  （曲率變化）
目前曲率 κ = κ0 + b/L，κ0 = 初始曲率（由中心線折線的轉角算出，繞 ref 為正）。

線性梁：M1 = EI/L (6a − b)，M2 = EI/L (6a + b)。這裡改成
    M1 = EI/L (6a φ(κ) − L g)，M2 = EI/L (6a φ(κ) + L g)
    g = ∫_{κ0}^{κ} φ(k) dk = [atan(√C κ) − atan(√C κ0)] / √C
→ 增量勁度 dM/dκ = EI φ(κ)；C = 0 時與線性梁完全相同。
切線矩陣仍由數值微分求得（和 CorotFrame 相同），因此不需推導。
=============================================================================
"""
from __future__ import annotations

import numpy as np

from .elements import FrameGroup
from .nonlinear import CorotFrame


def phi(kappa, C):
    return 1.0 / (1.0 + C * np.asarray(kappa) ** 2)


def _G(k, C):
    """∫0^k φ dk"""
    if C <= 0:
        return k
    s = np.sqrt(C)
    return np.arctan(s * k) / s


def element_curvature(points, conn, ref, window=2):
    """每個元素的初始曲率 κ0（繞 ref 方向為正）。

    conn 需為依序相連的鏈（頭戴、Frame 都是）。先算每個元素（線段）的切線角 ψ（在垂直 ref
    的平面內），再對「前後各 window 個元素」做 ψ 對弧長 s 的直線最小平方擬合，斜率 = κ。
    用擬合而不是相鄰兩段的夾角，是因為 CAD 取點或網格抽出的中心線常有小雜訊，
    逐點的夾角會讓曲率亂跳。
    """
    P = np.asarray(points, float)
    conn = np.asarray(conn, int)
    ref = np.asarray(ref, float) / np.linalg.norm(ref)
    d = P[conn[:, 1]] - P[conn[:, 0]]
    L = np.linalg.norm(d, axis=1)
    u = d[0] - (d[0] @ ref) * ref
    u /= np.linalg.norm(u)
    v = np.cross(ref, u)
    psi = np.unwrap(np.arctan2(d @ v, d @ u))           # 繞 ref 逆時針為正
    s = np.cumsum(L) - L / 2                             # 元素中點的弧長
    n = len(conn)
    k = np.empty(n)
    for e in range(n):
        lo, hi = max(0, e - window), min(n, e + window + 1)
        if hi - lo < 2:
            k[e] = 0.0
            continue
        ss, pp = s[lo:hi], psi[lo:hi]
        k[e] = np.polyfit(ss, pp, 1)[0]
    return k


class CurlingFrameGroup(FrameGroup):
    """平面內 EI 隨曲率變化的梁群組。EIy 傳入「未折減」值；線性勁度用 EIy·φ(κ0)。"""

    def __init__(self, conn, EA, GJ, EIy, EIz, ref, C, nodes, A=None, Wy=None, Wz=None):
        super().__init__(conn, EA, GJ, EIy, EIz, ref, A=A, Wy=Wy, Wz=Wz)
        self.C = float(C)
        self.EIy_raw = self.EIy.copy()
        # 用整條線一起算節點轉角（需要相鄰元素）；ref 取第一個元素（平面頭戴 ref 都相同）
        self.kappa0 = element_curvature(nodes, self.conn, self.ref[0])
        self.EIy = self.EIy_raw * phi(self.kappa0, self.C)
        self.corot_class = CurlingCorotFrame


class CurlingCorotFrame(CorotFrame):
    def local_forces(self, e, d0):
        """局部內力 [N, Mx1, My1, Mz1, Mx2, My2, Mz2]；平面內彎矩（第 2、5 個）用曲率相關的定律。"""
        g = self.group
        fl = d0 @ self.k7[e].T
        L, EI, C, k0 = self.L0[e], g.EIy_raw[e], g.C, g.kappa0[e]
        a = 0.5 * (d0[..., 2] + d0[..., 5])
        b = d0[..., 5] - d0[..., 2]
        k = k0 + b / L
        gk = _G(k, C) - _G(k0, C)
        ph = phi(k, C)
        fl = fl.copy()
        fl[..., 2] = EI / L * (6 * a * ph - L * gk)
        fl[..., 5] = EI / L * (6 * a * ph + L * gk)
        return fl

    def _force(self, e, x, R):
        x = x - x[..., :1, :]
        hv = self._steps(e, 1e-6)
        D = np.concatenate([np.diag(hv), -np.diag(hv)])
        xs, Rs = self._perturb(x[..., None, :, :], R[..., None, :, :, :], D)
        ds = self.local_deformation(e, xs, Rs)
        B = np.swapaxes((ds[..., :12, :] - ds[..., 12:, :]) / (2 * hv[:, None]), -1, -2)
        d0 = self.local_deformation(e, x, R)
        fl = self.local_forces(e, d0)
        return np.einsum("...ki,...k->...i", B, fl), d0, fl

    def end_forces(self, e, x, R):
        return self.local_forces(e, self.local_deformation(e, x, R))
