"""快速夾持力流程：和曲梁解析解（Castigliano）比較。"""
import numpy as np

from fem3d.quick import BeamLine, QuickClamp

R, E, b, h = 80.0, 2000.0, 20.0, 3.0
EI = E * b * h**3 / 12


def quarter_arc(n=61):
    th = np.linspace(0, np.pi / 2, n)
    return np.column_stack([R * np.sin(th), R * np.cos(th)])


def flexibility(L):
    """四分之一圓弧（頭頂固定），末端往下接長 L 的剛性臂，在臂端施加水平力 P：
    M(θ) = P (R cos θ + L) → δ/P = R/EI [R² π/4 + 2 R L + L² π/2]（忽略軸向變形）"""
    return R / EI * (R**2 * np.pi / 4 + 2 * R * L + L**2 * np.pi / 2)


def test_hinge_at_band_end():
    q = QuickClamp(BeamLine.from_arrays(quarter_arc(), E, 0.38, b=b, h=h), (R, 0.0))
    res = q.run(0.01, n_steps=1)
    assert np.isclose(res.force[-1], 0.01 / flexibility(0.0), rtol=2e-3)


def test_rigid_arm_to_hinge():
    q = QuickClamp(BeamLine.from_arrays(quarter_arc(), E, 0.38, b=b, h=h), (R, -30.0))
    res = q.run(0.01, n_steps=1)
    assert np.isclose(res.force[-1], 0.01 / flexibility(30.0), rtol=2e-3)


def test_rigid_from_middle_is_stiffer_and_frame_adds_force():
    band = BeamLine.from_arrays(quarter_arc(), E, 0.38, b=b, h=h)
    f_all = QuickClamp(band, (R, -30.0)).run(0.01, n_steps=1).force[-1]
    f_mid = QuickClamp(band, (R, -30.0), rigid_from=40).run(0.01, n_steps=1).force[-1]
    assert f_mid > f_all
    th = np.linspace(0, np.pi / 2, 41)
    fr = BeamLine.from_arrays(np.column_stack([75 * np.sin(th), 75 * np.cos(th)]), E, 0.38,
                              b=10.0, h=1.5)
    res = QuickClamp(band, (R, -30.0), frame=fr).run(0.01, n_steps=1)
    assert res.force[-1] > f_all
    assert np.isfinite(res.frame_axial[-1])
