"""3D 實體元素驗證：剛體模態、體積、patch test、懸臂梁收斂、gmsh 節點順序。"""
import numpy as np
import pytest

from fem3d import Model, SolidGroup
from fem3d.mesh import box_hex8, hex8_to_tet4, tet4_to_tet10

E, NU = 2500.0, 0.38


def box_mesh(etype, Lx, Ly, Lz, nx, ny, nz):
    nodes, conn = box_hex8(Lx, Ly, Lz, nx, ny, nz)
    if etype == "hex8":
        return nodes, conn
    conn = hex8_to_tet4(nodes, conn)
    if etype == "tet4":
        return nodes, conn
    return tet4_to_tet10(nodes, conn)


@pytest.mark.parametrize("etype", ["tet4", "tet10", "hex8"])
def test_element_rigid_modes_and_volume(etype):
    nodes, conn = box_mesh(etype, 2.0, 3.0, 4.0, 1, 1, 1)
    g = SolidGroup(conn, etype, E, NU)
    assert abs(g.volume(nodes) - 24.0) < 1e-10
    k = g.stiffness(0, nodes[conn[0]])
    np.testing.assert_allclose(k, k.T, atol=1e-9 * abs(k).max())
    ev = np.linalg.eigvalsh(k)
    assert np.sum(np.abs(ev) < 1e-8 * ev.max()) == 6


@pytest.mark.parametrize("etype", ["tet4", "tet10", "hex8"])
def test_patch_test(etype):
    """邊界給線性位移場 u = A x，內部節點必須精確重現，且每個高斯點應力相同。"""
    nodes, conn = box_mesh(etype, 1.0, 1.0, 1.0, 3, 3, 3)
    rng = np.random.default_rng(1)
    # 擾動內部節點，確認扭曲元素也能通過（tet10 邊中點跟著頂點移動以保持直邊）
    on_bnd = np.any((nodes < 1e-9) | (nodes > 1 - 1e-9), axis=1)
    if etype != "tet10":
        nodes[~on_bnd] += rng.uniform(-0.08, 0.08, size=(np.sum(~on_bnd), 3))
    Agrad = rng.normal(scale=1e-3, size=(3, 3))
    u_exact = nodes @ Agrad.T

    m = Model(nodes, 3)
    g = m.add_group(SolidGroup(conn, etype, E, NU))
    for a in np.where(on_bnd)[0]:
        for d in range(3):
            m.fix(a, d, u_exact[a, d])
    m.solve()
    np.testing.assert_allclose(m.nodal(), u_exact, atol=1e-12)

    s = g.gauss_stresses(m).reshape(-1, 6)
    np.testing.assert_allclose(s, np.broadcast_to(s[0], s.shape), atol=1e-9)


def cantilever_tip(etype, n):
    L, b, h, P = 100.0, 10.0, 10.0, 1.0
    nodes, conn = box_mesh(etype, L, b, h, n, 2, 2)
    m = Model(nodes, 3)
    m.add_group(SolidGroup(conn, etype, E, NU))
    m.fix(np.where(nodes[:, 0] < 1e-9)[0], [0, 1, 2])
    tip = np.where(nodes[:, 0] > L - 1e-9)[0]
    for a in tip:                                    # 尖端總力 P（-z）平均分配
        m.add_force(a, 2, -P / len(tip))
    m.solve()
    w = -m.nodal()[tip, 2].mean()
    return w / (P * L**3 / (3 * E * b * h**3 / 12))  # 和梁理論比值


def test_cantilever_tet10_close_to_beam_theory():
    # 實體會比 Euler 梁稍軟（剪切變形）或稍硬（固定端拘束 Poisson 效應），約 ±3%
    assert abs(cantilever_tip("tet10", 10) - 1) < 0.03


def test_tet4_and_hex8_are_stiff_in_bending():
    """說明為何頭戴建議用 Tet10：同樣網格下 Tet4、Hex8 嚴重偏硬。"""
    assert cantilever_tip("tet4", 10) < 0.6
    assert cantilever_tip("hex8", 10) < 0.9


def test_tet10_ordering_matches_gmsh():
    gmsh = pytest.importorskip("gmsh")
    from fem3d.elements.solid import _tet10
    gmsh.initialize()
    try:
        ref = np.array(gmsh.model.mesh.getElementProperties(11)[4]).reshape(-1, 3)
    finally:
        gmsh.finalize()
    N = np.array([_tet10(p)[0] for p in ref])        # N_i(x_j) 應為單位矩陣
    np.testing.assert_allclose(N, np.eye(10), atol=1e-12)
