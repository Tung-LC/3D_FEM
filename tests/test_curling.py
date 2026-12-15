"""φ(κ) = 1/(1 + Cκ²) 的曲率相關梁。"""
import numpy as np

from fem3d.curling import element_curvature, phi
from fem3d.quick import BeamLine, QuickClamp

R, E, b, h = 80.0, 2000.0, 20.0, 3.0


def arc(n=61):
    th = np.linspace(0, np.pi / 2, n)
    return np.column_stack([R * np.sin(th), R * np.cos(th), 0 * th])


def test_curvature_of_circle():
    P = arc()
    conn = np.column_stack([np.arange(60), np.arange(1, 61)])
    k = element_curvature(P, conn, (0, 0, 1))
    assert np.allclose(k, -1 / R, rtol=1e-3)          # 順時針 → 繞 +Z 為負


def test_zero_C_is_plain_beam():
    f = [QuickClamp(BeamLine.from_arrays(arc(), E, 0.38, b=b, h=h, curl_C=C), (R, -30.0))
         .run(40.0, n_steps=8).force[-1] for C in (0.0, 1e-12)]
    assert np.isclose(f[0], f[1], rtol=1e-6)


def test_linear_matches_constant_phi_and_stiffens():
    C = (1 / 0.5 - 1) * R**2                           # φ(1/R) = 0.5
    const = QuickClamp(BeamLine.from_arrays(arc(), E, 0.38, b=b, h=h, EI_factor=0.5), (R, -30.0))
    curl = QuickClamp(BeamLine.from_arrays(arc(), E, 0.38, b=b, h=h, curl_C=C), (R, -30.0))
    assert np.isclose(const.run(0.01, n_steps=1).force[-1], curl.run(0.01, n_steps=1).force[-1],
                      rtol=1e-4)
    # 撐開 → 曲率變小 → φ 變大 → 比固定 φ 硬
    assert curl.run(60.0, n_steps=12).force[-1] > 1.2 * const.run(60.0, n_steps=12).force[-1]
    assert np.isclose(phi(1 / R, C), 0.5)
