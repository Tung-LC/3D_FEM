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
