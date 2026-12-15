"""介面用到的核心功能：CAD 座標判斷/轉換、外表面、變形對應、STL。"""
import numpy as np
import pytest

from fem3d.cadframe import CadFrame, detect_frame
from fem3d.surface import SurfaceMap, boundary_triangles, decimate, mirror, write_stl


def _arch(x0=0.0, up="y", half=False, n=200):
    """半圓弧頭戴的點（CAD 座標），頭頂在 x0。"""
    t = np.linspace(0 if half else -np.pi / 2, np.pi / 2, n)
    x, u = x0 + 80 * np.sin(t), 80 * np.cos(t)
    w = np.linspace(-15, 15, n)
    return np.column_stack([x, u, w]) if up == "y" else np.column_stack([x, w, u])


@pytest.mark.parametrize("up", ["y", "z"])
@pytest.mark.parametrize("half", [False, True])
def test_detect_frame(up, half):
    fr = detect_frame(_arch(x0=37.0, up=up, half=half))
    assert fr.up == up and fr.half == half
    assert np.isclose(fr.x0, 37.0, atol=0.1)


def test_detect_left_half_rejected():
    P = _arch(half=True)
    P[:, 0] *= -1
    with pytest.raises(ValueError):
        detect_frame(P)


@pytest.mark.parametrize("up", ["y", "z"])
def test_frame_round_trip(up):
    fr = CadFrame(up, 12.5)
    p = np.array([[95.0, -3.0, 40.0]])
    q = fr.to_model(p)
    assert np.allclose(fr.to_cad(q), p)
    left = p.copy()
    left[0, 0] = 2 * 12.5 - 95.0                   # 左邊的轉軸 → 換到右邊
    assert np.allclose(fr.to_model(left)[:, 0], q[:, 0])


def test_boundary_triangles_two_tets():
    conn = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    tri = boundary_triangles(conn)
    assert len(tri) == 6                           # 共用面 (1,2,3) 不在外表面
    assert not any(set(t) == {1, 2, 3} for t in tri.tolist())


def test_decimate_reduces():
    rng = np.random.default_rng(1)
    X = rng.random((3000, 3)) * 100
    tri = rng.integers(0, 3000, (20000, 3))
    Xd, td = decimate(X, tri, max_tri=2000)
    assert len(td) <= 2000 and td.max() < len(Xd)


def test_surface_map_rigid_rotation():
    """整條頭戴繞原點剛體轉 θ、各節點轉角 θ → 表面點也剛好轉 θ。"""
    t = np.linspace(0, np.pi / 2, 30)
    band0 = np.column_stack([80 * np.sin(t), 80 * np.cos(t), 0 * t])
    rng = np.random.default_rng(2)
    s = rng.uniform(0, np.pi / 2, 500)
    r = 80 + rng.uniform(-3, 3, 500)
    xyz = np.column_stack([r * np.sin(s), r * np.cos(s), rng.uniform(-10, 10, 500)])
    th = 0.3
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    sm = SurfaceMap(xyz, band0)
    out = sm.deform(band0 @ R.T, np.full(len(band0), th))
    assert np.allclose(out, xyz @ R.T, atol=1e-9)


def test_mirror_and_stl(tmp_path):
    xyz = np.array([[1.0, 0, 0], [2, 0, 0], [1, 1, 0]])
    tri = np.array([[0, 1, 2]])
    X2, T2 = mirror(xyz, tri)
    assert len(X2) == 6 and np.allclose(X2[3:, 0], -xyz[:, 0])
    p = tmp_path / "a.stl"
    write_stl(p, X2, T2)
    assert p.stat().st_size == 84 + 50 * 2


def test_gui_smoke():
    """有 tkinter 與螢幕時：建立視窗、開空白狀態、關閉（版面要在 Windows 實測）。"""
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("沒有顯示器")
    import clamp_gui

    app = clamp_gui.App(root)
    root.update()
    assert app.case is None or app.case["q"] is not None
    root.destroy()
