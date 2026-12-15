"""3D 構架元素驗證：懸臂梁解析解、剛體模態、旋轉不變性、頭戴解析解。"""
import numpy as np
import pytest

from fem3d import FrameGroup, Model, rectangle, shear_modulus
from fem3d.elements.frame3d import local_axes
from fem3d.headband import (apply_spread, arc_centerline, centerline_frame_model,
                            quarter_arc_spread_compliance)

E, NU = 2500.0, 0.38                     # 塑膠，MPa
G = shear_modulus(E, NU)
SEC = rectangle(b=20.0, h=3.0)           # mm


def cantilever(direction, n=10, L=100.0):
    """沿 direction 方向、n 個元素的懸臂梁，節點 0 固定。ref 取一個不平行的向量。"""
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    nodes = np.outer(np.linspace(0, L, n + 1), direction)
    conn = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    ref = np.array([0.3, 1.0, 0.2])
    m = Model(nodes, 6)
    g = m.add_group(FrameGroup.from_section(conn, E, G, SEC, ref))
    m.fix(0, range(6))
    _, lam = local_axes(nodes[0], nodes[1], ref)
    return m, g, lam, n


@pytest.mark.parametrize("direction", [(1, 0, 0), (0, 0, 1), (1, 2, 3)])
def test_cantilever_analytical(direction):
    L, P, T = 100.0, 1.0, 10.0
    m, g, lam, tip = cantilever(direction, L=L)
    ex, ey, ez = lam
    # 尖端同時施加局部 y、z 方向的力與繞 x 軸的扭矩（轉成全域分量）
    for d in range(3):
        m.add_force(tip, d, P * ey[d] + 2 * P * ez[d])
        m.add_force(tip, 3 + d, T * ex[d])
    m.solve()
    U = m.nodal()[tip]
    u_local, th_local = lam @ U[:3], lam @ U[3:]
    np.testing.assert_allclose(u_local[1], P * L**3 / (3 * E * SEC.Iz), rtol=1e-10)
    np.testing.assert_allclose(u_local[2], 2 * P * L**3 / (3 * E * SEC.Iy), rtol=1e-10)
    np.testing.assert_allclose(th_local[0], T * L / (G * SEC.J), rtol=1e-10)
    assert abs(u_local[0]) < 1e-12


def test_rigid_body_modes():
    g = FrameGroup.from_section([[0, 1]], E, G, SEC, (0, 1, 0))
    k = g.stiffness(0, np.array([[0, 0, 0], [3.0, 1.0, 2.0]]))
    np.testing.assert_allclose(k, k.T, atol=1e-9 * abs(k).max())
    ev = np.linalg.eigvalsh(k)
    assert np.sum(np.abs(ev) < 1e-9 * ev.max()) == 6     # 3 平移 + 3 轉動


def test_end_forces_equilibrium():
    m, g, lam, tip = cantilever((1, 0, 0))
    for d in range(3):                   # 沿局部 y 方向施力 5 N
        m.add_force(tip, d, 5.0 * lam[1, d])
    m.solve()
    f = g.end_forces(m)
    # 根部彎矩 = P L，尖端彎矩 = 0
    assert abs(abs(f[0, 5]) - 5.0 * 100.0) < 1e-8
    assert abs(f[-1, 11]) < 1e-8


def test_headband_arc_vs_castigliano():
    """半圓頭戴兩端撐開：FEM 與解析解 δ = P π R³ / (4 E I) 比較。"""
    R, d = 80.0, 10.0
    pts = arc_centerline(R, n=201)
    m, g = centerline_frame_model(pts, b=20.0, h=3.0, E=E, nu=NU)
    apply_spread(m, 0, len(pts) - 1, d)
    m.solve()
    P = m.reaction_sum(len(pts) - 1, 0)
    P_exact = d / quarter_arc_spread_compliance(R, E * SEC.Iy)
    # 梁模型含軸向變形，解析解只算彎曲 → 差異約 (h/R)² 等級
    assert abs(P / P_exact - 1) < 2e-3
    # 左右夾持力相等、方向相反
    assert abs(m.reaction_sum(0, 0) + P) < 1e-9 * abs(P)
