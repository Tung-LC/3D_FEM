"""等效斷面校正（方案 B）：用 3D 實體算出斷面變形造成的勁度折減，再放回梁模型。

=============================================================================
為什麼需要
=============================================================================
梁理論假設「斷面形狀不變」。ㄇ 字型這類「彎曲的開口薄壁斷面」在頭戴撐開（曲率改變）時，
腹板會在寬度方向被彎曲（翼板捲曲，flange curling），翼板靠向中性軸，等效 I 變小，
梁模型會高估夾持力。（LS-DYNA 用 rigid link 維持斷面形狀時差異變小，就是這個原因。）

=============================================================================
做法
=============================================================================
    1. 同一個幾何（斷面 + 弧 + 直腳）做兩個「線性」分析，每側撐開同樣的小位移：
           a. Tet10 實體（半邊 + 對稱）    → 夾持力 F_solid（含斷面變形）
           b. 梁模型（斷面性質由多邊形算出）→ 夾持力 F_beam （斷面不變形）
    2. 折減係數 φ = F_solid / F_beam
    3. 之後的大變形梁分析使用 EI_eff = φ · EI

驗證：等 I 的實心矩形斷面（不會捲曲），φ = 1.002（見 docs）。

假設與限制：
    - φ 由線性分析求得，假設大變形時折減比例不變。是否成立需要用非線性實體或
      LS-DYNA 驗證（撐開量越大越需要確認）。
    - 只校正「撐開方向」的彎曲勁度 EI；EA、側向 EI、GJ 沿用斷面計算值。
=============================================================================
"""
import time

import numpy as np

from .cad_section import polygon_properties
from .core import Model
from .elements import FrameGroup, SolidGroup
from .headband import apply_spread
from .materials import shear_modulus
from .sections import rectangle


def arc_with_legs(r, leg, n_arc=120, n_leg=8):
    """半圓（半徑 r，弧心在原點）+ 兩隻往下的直腳（長 leg）的中心線點。"""
    th = np.linspace(-np.pi / 2, np.pi / 2, n_arc + 1)
    arc = np.column_stack([r * np.sin(th), 0 * th, r * np.cos(th)])
    if leg <= 0:
        return arc
    z = np.linspace(0, -leg, n_leg + 1)[1:]
    left = np.column_stack([-r + 0 * z, 0 * z, z])[::-1]
    right = np.column_stack([r + 0 * z, 0 * z, z])
    return np.vstack([left, arc, right])


def beam_model(section, leg, E, nu, EI_factor=1.0, n_arc=120):
    """以斷面多邊形建立整條頭戴的梁模型（兩端為耳罩端），回傳 (model, group, 右端節點)。"""
    p = polygon_properties(section)
    pts = arc_with_legs(p["cr"], leg, n_arc)
    conn = np.column_stack([np.arange(len(pts) - 1), np.arange(1, len(pts))])
    # 扭轉常數：薄壁開口斷面 J ≈ Σ b t³ / 3，這裡用等面積的矩形近似（撐開分析中不重要）
    J = rectangle(p["A"] / 2.0, 2.0).J
    m = Model(pts, 6)
    g = m.add_group(FrameGroup(conn, E * p["A"], shear_modulus(E, nu) * J,
                               EI_factor * E * p["I_bend"], E * p["I_lat"], ref=(0, 1, 0)))
    return m, g, len(pts) - 1


def solid_spread(section, leg, E, nu, size, spread=1.0, verbose=False):
    """半邊 Tet10 實體，每側撐開 spread，回傳 (夾持力, model, group)。"""
    from .gmsh_io import swept_section_solid

    t0 = time.time()
    nodes, conn, _ = swept_section_solid(section, leg, size, order=2, half=True)
    m = Model(nodes, 3)
    g = m.add_group(SolidGroup(conn, "tet10", E, nu))
    tol = 1e-6
    sym = np.where(np.abs(nodes[:, 0]) < tol)[0]                     # 對稱面 X = 0
    foot = np.where(np.abs(nodes[:, 2] + leg) < tol)[0] if leg > 0 else \
        np.where((np.abs(nodes[:, 2]) < tol) & (nodes[:, 0] > 0))[0]  # 耳罩端
    m.fix(sym, 0, 0.0)                                                # 對稱：不能左右動
    rc = polygon_properties(section)["cr"]
    mid = sym[np.argsort(np.abs(nodes[sym, 2] - rc))]
    front = mid[np.argmax(nodes[mid, 1])]
    back = mid[np.argmin(nodes[mid, 1])]
    m.fix([front, back], 2, 0.0)                                      # 排除上下平移、繞 X 轉
    m.fix(front, 1, 0.0)                                              # 排除前後平移
    m.fix(foot, 0, spread)
    m.solve()
    F = m.reaction_sum(foot, 0)
    if verbose:
        print(f"  實體：{len(nodes)} 節點、{len(conn)} Tet10、{3 * len(nodes)} 自由度，"
              f"{time.time() - t0:.0f} s")
    return F, m, g


def bending_factor(section, leg, E=2500.0, nu=0.38, size=2.0, spread=1.0, verbose=False):
    """折減係數 φ = F_solid / F_beam（線性）。回傳 (φ, F_solid, F_beam)。"""
    m, _, right = beam_model(section, leg, E, nu)
    apply_spread(m, 0, right, spread)
    m.solve()
    F_beam = m.reaction_sum(right, 0)
    F_solid, _, _ = solid_spread(section, leg, E, nu, size, spread, verbose)
    return F_solid / F_beam, F_solid, F_beam


# =============================================================================
# φ 隨曲率變化：φ(κ) = 1/(1 + C κ²)（fem3d.curling）。只需校正一個常數 C。
# =============================================================================
def fit_curl_C(force_of_C, target, C_max=1e7):
    """找 C 使 force_of_C(C) = target。force_of_C 隨 C 單調遞減（C 越大斷面越軟）。

    force_of_C : 函式，給 C 回傳梁模型的「線性」夾持力（例如 QuickClamp 撐開 0.01 mm）
    target     : 同一條件下 3D 實體的夾持力
    以 log C 做二分法；C = 0 時的梁力必須大於 target（梁理論本來就偏硬）。
    """
    from scipy.optimize import brentq

    f0 = force_of_C(0.0)
    if f0 <= target:
        raise ValueError(f"梁模型（C = 0）的力 {f0:.4g} 已小於實體 {target:.4g}，不需要斷面折減")
    lo, hi = -2.0, 0.0
    while force_of_C(10.0**hi) > target:       # 往上找到夠軟的 C（φ 太小時非線性求解會失敗，所以逐步找）
        lo, hi = hi, hi + 1.0
        if 10.0**hi > C_max:
            raise ValueError("找不到符合的 C（斷面折減過大）")
    return 10.0 ** brentq(lambda lc: force_of_C(10.0**lc) - target, lo, hi, xtol=1e-5)


def half_band_line(section, leg, E, nu, n_arc=60, n_leg=8, **kw):
    """arc_with_legs 的右半邊（頭頂 → 腳底），轉成 quick 用的座標（X 左右、Y 上下）。"""
    from .quick import BeamLine

    p = polygon_properties(section)
    full = arc_with_legs(p["cr"], leg, 2 * n_arc, n_leg)
    half = full[len(full) // 2:]
    P = np.column_stack([half[:, 0], half[:, 2], 0 * half[:, 0]])
    c = np.abs(np.asarray(section)[:, 1] - p["cr"]).max()
    return BeamLine.from_arrays(P, E, nu, A=p["A"], I_bend=p["I_bend"], I_lat=p["I_lat"], c=c, **kw)


def curl_C_from_solid(section, leg, E=2500.0, nu=0.38, size=2.0, verbose=False):
    """參數化斷面：Tet10 實體（腳底撐開 1 mm、轉動與上下放開 = 轉軸在腳底）→ C。

    回傳 (C, F_solid, F_beam(C=0))。同一條件下，固定 φ = F_solid / F_beam(C=0)。
    """
    from .quick import QuickClamp

    F_solid, _, _ = solid_spread(section, leg, E, nu, size, spread=1.0, verbose=verbose)
    d = 0.01

    def force(C):
        bl = half_band_line(section, leg, E, nu, curl_C=C)
        return QuickClamp(bl, bl.points[-1, :2]).run(d, n_steps=1).force[-1] / d

    F0 = force(0.0)
    return fit_curl_C(force, F_solid), F_solid, F0


# =============================================================================
# 實際網格的校正（半模型，x ≥ 0，對稱面 x = 0）
# =============================================================================
def clamp_compliance_solid(X, conn, E, nu, rigid, hinge, top_point, verbose=False):
    """線性 Tet10：轉軸處「只有水平力」時的柔度 δx/Fx（mm/N）。E：純量或逐元素陣列。

    邊界條件（和 fem3d.quick 的梁模型相同）：
        對稱面 x = 0 的節點：ux = 0；最靠近 top_point 的對稱面節點：uy = 0（排除上下平移）
        剛體區節點 rigid：給定三種剛體運動（uz = 0）
            1. X 平移 1   2. Y 平移 1   3. 繞轉軸（Z 方向軸、通過 hinge）轉 1 rad 的小轉動
    三種運動的反力合成 3×3 勁度 K（廣義力 = Fx、Fy、對轉軸的彎矩）。
    轉軸可以自由上下滑、自由轉 → 只有 Fx：柔度 = (K⁻¹)[0, 0]。
    回傳 (柔度, K)。
    """
    import scipy.sparse.linalg as spla

    t0 = time.time()
    m = Model(X, 3)
    E = np.asarray(E, float)
    if E.ndim == 0:
        m.add_group(SolidGroup(conn, "tet10", float(E), nu))
    else:                                            # 逐元素 E（多零件）：同 E 的元素一組
        if len(E) != len(conn):
            raise ValueError(f"E 有 {len(E)} 個值，元素有 {len(conn)} 個")
        for e in np.unique(E):
            m.add_group(SolidGroup(conn[E == e], "tet10", float(e), nu))
    sym = np.where(np.abs(X[:, 0]) < 1e-6 * max(np.ptp(X, axis=0).max(), 1.0))[0]
    if len(sym) == 0:
        raise ValueError("網格沒有 x = 0 的對稱面節點：請用半模型（x ≥ 0），對稱面在 x = 0")
    top = sym[np.argmin(np.linalg.norm(X[sym] - np.asarray(top_point, float), axis=1))]
    rigid = np.asarray(rigid, int)
    K = m.assemble().tocsr()
    pd = np.unique(np.r_[3 * sym, 3 * top + 1, (3 * rigid[:, None] + np.arange(3)).ravel()])
    fr = np.setdiff1d(np.arange(m.n_dof), pd)
    lu = spla.splu(K[fr][:, fr].tocsc())
    ix, iy = 3 * rigid, 3 * rigid + 1
    dx, dy = X[rigid, 0] - hinge[0], X[rigid, 1] - hinge[1]
    Kg = np.empty((3, 3))
    for case in range(3):
        u = np.zeros(m.n_dof)
        if case < 2:
            u[3 * rigid + case] = 1.0
        else:
            u[ix], u[iy] = -dy, dx
        u[fr] = lu.solve(-(K[fr][:, pd] @ u[pd]))
        r = K @ u
        Kg[case] = [r[ix].sum(), r[iy].sum(), (dx * r[iy] - dy * r[ix]).sum()]
    if verbose:
        print(f"  實體：{len(X)} 節點、{len(conn)} Tet10、剛體區 {len(rigid)} 節點，{time.time() - t0:.0f} s")
    return np.linalg.inv(Kg)[0, 0], Kg


def curl_C_for_clamp(make_clamp, compliance):
    """找 C 使 QuickClamp 的線性柔度 = 實體柔度。make_clamp(C) 回傳 QuickClamp。

    回傳 (C, 固定 φ)。固定 φ 只供參考（大變形時會低估，見 fem3d.curling）。
    """
    from scipy.optimize import brentq

    d = 0.01
    target = d / compliance
    C = fit_curl_C(lambda C: make_clamp(C).run(d, n_steps=1).force[-1], target)

    def force_const(p):
        q = make_clamp(0.0)
        q.band.EI_factor = p
        return q.run(d, n_steps=1).force[-1] - target

    phi_const = float("nan")                         # 只供參考，找不到就略過
    try:
        if force_const(1.0) <= 0:
            return C, 1.0
        hi, lo = 1.0, 0.5                            # 從 1 往下減半找下界（太軟會不收斂）
        while force_const(lo) > 0:
            hi, lo = lo, lo / 2
            if lo < 0.01:
                return C, phi_const
        phi_const = brentq(force_const, lo, hi, xtol=1e-4)
    except (ValueError, RuntimeError):
        pass
    return C, phi_const
