"""大變形（共旋轉梁 + Newton-Raphson）驗證。"""
import numpy as np
import pytest

from fem3d import FrameGroup, Model
from fem3d.nonlinear import solve_nonlinear
from fem3d.rotations import exp_so3, log_so3

EI, EA, GJ = 1.0e4, 1.0e8, 1.0e4
L = 10.0


def straight_cantilever(n, R=np.eye(3)):
    """沿 R·x 軸、n 個元素的懸臂梁，ref 為 R·y。"""
    nodes = np.outer(np.linspace(0, L, n + 1), R[:, 0])
    conn = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    m = Model(nodes, 6)
    m.add_group(FrameGroup(conn, EA, GJ, EI, EI, ref=R[:, 1]))
    m.fix(0, range(6))
    return m, n


def test_rotation_maps_roundtrip():
    rng = np.random.default_rng(3)
    th = rng.normal(size=(50, 3))
    th *= (rng.uniform(0, 3.0, 50) / np.linalg.norm(th, axis=1))[:, None]
    th[0] = 1e-9
    np.testing.assert_allclose(log_so3(exp_so3(th)), th, atol=1e-10)
    Rm = exp_so3(th)
    np.testing.assert_allclose(Rm @ np.swapaxes(Rm, -1, -2), np.broadcast_to(np.eye(3), Rm.shape), atol=1e-12)


def test_small_load_matches_linear():
    m, tip = straight_cantilever(8)
    m.add_force(tip, 1, 1e-4)
    solve_nonlinear(m, n_steps=1)
    v = m.nodal()[tip, 1]
    np.testing.assert_allclose(v, 1e-4 * L**3 / (3 * EI), rtol=1e-6)


def test_end_moment_rolls_into_circle():
    """端點彎矩 M = 2π EI / L：梁捲成一個完整的圓，尖端回到固定端（精確解）。

    任意 M 的精確解：曲率 κ = M/EI，尖端 x = sin(κL)/κ，y = (1 − cos(κL))/κ。
    """
    m, tip = straight_cantilever(20)
    M = np.pi * EI / L                 # 半圓（θ = π）
    m.add_force(tip, 5, M)             # 繞 z 軸的彎矩
    solve_nonlinear(m, n_steps=4)
    k = M / EI
    U = m.nodal()
    np.testing.assert_allclose(L + U[tip, 0], np.sin(k * L) / k, atol=2e-3 * L)
    np.testing.assert_allclose(U[tip, 1], (1 - np.cos(k * L)) / k, atol=2e-3 * L)

    m, tip = straight_cantilever(40)
    m.add_force(tip, 5, 2 * np.pi * EI / L)   # 完整的圓
    solve_nonlinear(m, n_steps=8)
    tip_pos = L + m.nodal()[tip, 0], m.nodal()[tip, 1]
    assert np.hypot(*tip_pos) < 3e-3 * L


def test_tip_load_mattiasson():
    """懸臂梁端點集中力的大變形經典解（Mattiasson 1981，橢圓積分）：
    PL²/EI = 1 → 尖端垂直位移 / L = 0.30172，水平縮短 / L = 0.05643。
    """
    m, tip = straight_cantilever(20)
    m.add_force(tip, 1, EI / L**2)
    solve_nonlinear(m, n_steps=5)
    U = m.nodal()[tip]
    np.testing.assert_allclose(U[1] / L, 0.30172, atol=5e-4)
    np.testing.assert_allclose(-U[0] / L, 0.05643, atol=5e-4)


def test_frame_rotation_invariance():
    """同一個大變形問題放在任意 3D 方向，結果應該跟著旋轉。"""
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 2] *= -1
    P = EI / L**2

    m1, tip = straight_cantilever(10)
    m1.add_force(tip, 1, P)
    m1.add_force(tip, 2, 0.5 * P)
    solve_nonlinear(m1, n_steps=4)

    m2, _ = straight_cantilever(10, Q)
    f = Q @ np.array([0, P, 0.5 * P])
    for d in range(3):
        m2.add_force(tip, d, f[d])
    solve_nonlinear(m2, n_steps=4)

    np.testing.assert_allclose(m2.nodal()[tip, :3], Q @ m1.nodal()[tip, :3], atol=1e-6 * L)


def test_reactions_balance_external_force():
    m, tip = straight_cantilever(10)
    m.add_force(tip, 1, EI / L**2)
    solve_nonlinear(m, n_steps=3)
    assert abs(m.reactions[m.dof(0, 1)] + EI / L**2) < 1e-6 * EI / L**2


def test_rejects_solids():
    from fem3d import SolidGroup
    m = Model(np.eye(4, 3), 3)
    m.add_group(SolidGroup([[3, 0, 1, 2]], "tet4", 1.0, 0.3))
    with pytest.raises(ValueError):
        solve_nonlinear(m)
