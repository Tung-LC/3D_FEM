"""滑動約束驗證：兩根疊在一起、用滑塊連接的懸臂梁。

可以滑動 → 兩根梁之間不傳遞剪力，各自繞自己的中性軸彎曲，曲率相同：
    總彎曲勁度 = EI1 + EI2，尖端位移 = P L³ / (3 (EI1 + EI2))
（若完全黏死，會變成組合梁，勁度大很多 —— 這就是 frame 會不會「偷吃」夾持力的關鍵。）
"""
import numpy as np

from fem3d import FrameGroup, Model
from fem3d.nonlinear import solve_nonlinear
from fem3d.sliding import SlidingPairs

L, n, c = 100.0, 20, 2.0
EI1, EI2 = 4.0e5, 1.0e5            # 頭帶較硬、frame 較軟
EA, GJ = 1.0e7, 1.0e5


def layered(c=c):
    xs = np.linspace(0, L, n + 1)
    top = np.column_stack([xs, 0 * xs, 0 * xs])           # 頭帶：z = 0
    bot = np.column_stack([xs, 0 * xs, 0 * xs - c])       # frame：z = −c
    m = Model(np.vstack([top, bot]), 6)
    conn = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    m.add_group(FrameGroup(conn, EA, GJ, EI1, EI1, ref=(0, 1, 0)))
    m.add_group(FrameGroup(conn + n + 1, EA, GJ, EI2, EI2, ref=(0, 1, 0)))
    m.fix([0, n + 1], range(6))                           # 兩根梁根部都固定
    pairs = [(i, i + n + 1) for i in range(1, n + 1)]     # 除了根部，每個節點都有滑塊
    sl = SlidingPairs.from_headband(m, range(n + 1), pairs, k=1e8)
    return m, sl


def test_sliding_layers_bend_independently():
    m, sl = layered()
    P = 0.01                                              # 小載重 → 和線性理論比較
    m.add_force(n, 2, -P)                                 # 只在頭帶尖端施力
    solve_nonlinear(m, n_steps=1, constraints=[sl])
    w_tip = -m.nodal()[n, 2]
    np.testing.assert_allclose(w_tip, P * L**3 / (3 * (EI1 + EI2)), rtol=1e-4)
    # 兩根梁尖端一起動（法向不分開）
    np.testing.assert_allclose(m.nodal()[2 * n + 1, 2], m.nodal()[n, 2], rtol=1e-4)  # 差異為二階項 c·θ²/2
    # 有發生滑動：尖端滑動量 ≈ c × 尖端轉角
    x, R = m.nl_state[0], m.nl_state[1]
    _, s = sl.gaps(x, R)
    theta_tip = P * L**2 / (2 * (EI1 + EI2))
    np.testing.assert_allclose(abs(s[-1]), c * theta_tip, rtol=1e-3)


def test_sliding_large_deformation_end_moment():
    """大變形：頭帶尖端施加彎矩，兩層一起捲成約半圓，曲率 ≈ M / (EI1 + EI2)。"""
    m, sl = layered(c=0.2)
    M = np.pi * (EI1 + EI2) / L
    m.add_force(n, 4, -M)                                 # 繞 y 軸，使梁往 +z 彎
    solve_nonlinear(m, n_steps=8, constraints=[sl])
    k = M / (EI1 + EI2)
    U = m.nodal()
    tip = np.array([L + U[n, 0], U[n, 2]])
    exact = np.array([np.sin(k * L) / k, (1 - np.cos(k * L)) / k])
    assert np.linalg.norm(tip - exact) < 0.01 * L
    x, R = m.nl_state[0], m.nl_state[1]
    g, s = sl.gaps(x, R)
    assert np.abs(g).max() < 1e-3                         # 法向幾乎沒分開
    assert abs(s[-1]) > 0.1                               # 有明顯滑動（約 c × π）
