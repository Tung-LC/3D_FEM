"""核心與 3D 桁架的驗證。"""
import numpy as np
import pytest

from fem3d import Model, TrussGroup

# 原本 MATLAB FEM_BigHW_NEW.m 的 2D 桁架例題（節點、元素編號改為 0 起算）
NODES_2D = np.array([[0, 0], [2, 0], [4, 0], [-1, 1], [1, 1], [3, 1]], float)
ELEMS = np.array([[1, 2], [2, 3], [1, 5], [5, 2], [2, 6],
                  [6, 3], [4, 5], [5, 6], [4, 3]]) - 1
E, A = 200e9, 0.00203
FIX_2D = [0, 1, 6, 7]          # MATLAB DOFFix = [1,2,7,8]
FORCE_2D = (5, -10000.0)       # MATLAB DOFForce = [6, -10000]


def solve_2d_reference():
    """獨立寫的 2D 桁架求解（等同 MATLAB 版的做法），作為對照答案。"""
    n = len(NODES_2D)
    K = np.zeros((2 * n, 2 * n))
    for i, j in ELEMS:
        d = NODES_2D[j] - NODES_2D[i]
        L = np.hypot(*d)
        c, s = d / L
        k = E * A / L * np.outer([-c, -s, c, s], [-c, -s, c, s])
        idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(idx, idx)] += k
    F = np.zeros(2 * n)
    F[FORCE_2D[0]] = FORCE_2D[1]
    free = np.setdiff1d(np.arange(2 * n), FIX_2D)
    u = np.zeros(2 * n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    return u.reshape(n, 2)


def build_3d(R=np.eye(3)):
    nodes = np.column_stack([NODES_2D, np.zeros(len(NODES_2D))]) @ R.T
    m = Model(nodes, 3)
    m.add_group(TrussGroup(ELEMS, E, A))
    for g in FIX_2D:                       # 2D 第 g 個自由度 → 節點 g//2、方向 g%2
        m.fix(g // 2, g % 2, 0.0)
    m.fix(range(len(nodes)), 2, 0.0)       # 平面結構：所有 z 方向固定
    return m


def test_eft_rule():
    m = Model(np.zeros((5, 3)), 3)
    assert list(m.eft([0, 4])) == [0, 1, 2, 12, 13, 14]
    assert m.dof(2, 2) == 8               # 規劃文件：節點 3（0 起算為 2）的 z → 9（1 起算）


def test_planar_truss_matches_2d():
    m = build_3d()
    m.add_force(*divmod(FORCE_2D[0], 2), FORCE_2D[1])
    m.solve()
    U = m.nodal()
    np.testing.assert_allclose(U[:, :2], solve_2d_reference(), rtol=1e-10, atol=1e-15)
    assert np.allclose(U[:, 2], 0)
    # 力平衡：反力總和 = -外力
    assert abs(m.reactions.sum() + FORCE_2D[1]) < 1e-6


def test_truss_rotation_invariance():
    """整個結構在 3D 中任意旋轉 Q：元素勁度應滿足 k_rot = T k T^T，T = diag(Q, Q)。

    （平面桁架在 3D 中有平面外的機構，不能直接旋轉後求解，所以比較勁度矩陣。）
    """
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    nodes = np.column_stack([NODES_2D, np.zeros(len(NODES_2D))])
    g = TrussGroup(ELEMS, E, A)
    T = np.kron(np.eye(2), Q)
    for e, conn in enumerate(ELEMS):
        k_ref = g.stiffness(e, nodes[conn])
        k_rot = g.stiffness(e, nodes[conn] @ Q.T)
        np.testing.assert_allclose(k_rot, T @ k_ref @ T.T, rtol=1e-10, atol=1e-3)


def test_singular_detection():
    m = Model([[0, 0, 0], [1, 0, 0]], 3)
    m.add_group(TrussGroup([[0, 1]], 1.0, 1.0))
    m.fix(0, [0, 1, 2])
    with pytest.raises(RuntimeError):
        m.solve()
