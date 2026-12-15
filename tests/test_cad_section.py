import numpy as np

from fem3d.cad_section import fit_circle, polygon_properties, u_section
from fem3d.calibrate import arc_with_legs


def test_rectangle_properties():
    p = polygon_properties([[0, 0], [2, 0], [2, 3], [0, 3]])
    assert np.isclose(p["A"], 6) and np.isclose(p["cw"], 1) and np.isclose(p["cr"], 1.5)
    assert np.isclose(p["I_bend"], 2 * 3**3 / 12) and np.isclose(p["I_lat"], 3 * 2**3 / 12)


def test_u_section_area_and_orientation():
    P = u_section(34.0, 1.5, 7.5, 1.8, 84.5, inward=True)
    p = polygon_properties(P)
    assert np.isclose(p["A"], 34 * 1.5 + 2 * 1.8 * (7.5 - 1.5))
    assert np.isclose(p["cw"], 0.0, atol=1e-12)
    assert 84.5 - 7.5 < p["cr"] < 84.5          # 翼板朝內 → 形心在外表面以內


def test_fit_circle():
    th = np.linspace(0.2, 1.3, 30)
    xy = np.column_stack([3 + 50 * np.cos(th), -2 + 50 * np.sin(th)])
    c, r = fit_circle(xy)
    assert np.allclose(c, [3, -2]) and np.isclose(r, 50)


def test_arc_with_legs_geometry():
    pts = arc_with_legs(80.0, 20.0, n_arc=40, n_leg=4)
    assert np.allclose(pts[0], [-80, 0, -20]) and np.allclose(pts[-1], [80, 0, -20])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert seg.min() > 0
