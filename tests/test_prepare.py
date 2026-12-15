"""網格讀取、中心線抽取、prepare（斷面 CSV + 外部柔度）的測試。"""
import numpy as np
import pytest

from fem3d.mesh_section import centerline_from_mesh, corner_moments, subdivide
from fem3d.meshfile import _to_gmsh_tet10, load_tet_mesh
from fem3d.prepare import prepare
from fem3d.quick import BeamLine, QuickClamp, load_case

gmsh = pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def ring():
    """半圓環（中心線半徑 80、寬 10、厚 3），轉成 X 左右、Y 上。"""
    from fem3d.gmsh_io import headband_solid

    X, conn, _ = headband_solid(80.0, 10.0, 3.0, size=2.0, half=True)
    return X[:, [0, 2, 1]] * [1, 1, -1], conn          # (x, y, z) → (x, z, −y)


def test_subdivide_keeps_volume_and_moments():
    rng = np.random.default_rng(0)
    P = rng.random((5, 4, 3))
    V, c, M, _ = corner_moments(P)
    V8, c8, M8, _ = corner_moments(subdivide(P))
    assert len(V8) == 40
    for e in range(5):
        k = np.arange(e, 40, 5)                         # 第 e 個四面體的 8 個子四面體
        assert np.isclose(V8[k].sum(), V[e])
        d = c8[k] - c[e]
        M_sum = M8[k].sum(0) + np.einsum("k,ki,kj->ij", V8[k], d, d)
        assert np.allclose(M_sum, M[e])


def test_centerline_of_ring(ring):
    X, conn = ring
    sec = centerline_from_mesh(X, conn, ds=3.0, smooth=1)
    P = sec["points"]
    assert P[0, 0] < P[-1, 0]                           # 從頭頂開始
    r = np.hypot(P[:, 0], P[:, 1])
    inner = slice(3, -3)
    assert np.allclose(r[inner], 80.0, rtol=5e-3)
    assert np.allclose(sec["A"][inner], 30.0, rtol=0.03)
    assert np.allclose(sec["I_bend"][inner], 10 * 3 ** 3 / 12, rtol=0.06)
    assert np.allclose(sec["I_lat"][inner], 3 * 10 ** 3 / 12, rtol=0.06)


def test_read_k_tet10(tmp_path, ring):
    """寫成 LS-DYNA 的 Tet10（中點順序不同、兩行格式），讀回來要和原網格相同。"""
    X, conn = ring
    conn = conn[:50]
    dyna = conn[:, [0, 1, 2, 3, 4, 5, 6, 9, 8, 7]]       # gmsh → LS-DYNA 中點順序
    lines = ["*KEYWORD", "*NODE"]
    used = np.unique(conn)
    lines += [f"{i + 1:8d}{X[i, 0]:16.8f}{X[i, 1]:16.8f}{X[i, 2]:16.8f}" for i in used]
    lines.append("*ELEMENT_SOLID (ten nodes format)")
    for e, row in enumerate(dyna):
        lines.append(f"{e + 1:8d}{7:8d}")
        lines.append("".join(f"{n + 1:8d}" for n in row))
    lines.append("*END")
    path = tmp_path / "m.k"
    path.write_text("\n".join(lines))
    X2, c2 = load_tet_mesh(path, part=7)
    assert len(c2) == 50
    assert np.allclose(X2[c2], X[conn])


def test_reorder_rejects_bad_midside():
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    mids = np.array([[0.5, 0, 0]] * 6)                   # 全部擠在同一點
    with pytest.raises(ValueError):
        _to_gmsh_tet10(np.vstack([X, mids]), np.arange(10)[None])


def test_prepare_sections_and_compliance(tmp_path):
    """沒有網格：斷面 CSV + 外部柔度 → C；用寫出的 toml 算線性柔度要等於給定值。"""
    R, b, h = 80.0, 10.0, 2.0
    t = np.linspace(0, np.pi / 2, 31)
    csv = tmp_path / "sec.csv"
    with open(csv, "w") as f:
        f.write("x,y,A,I_bend\n")
        for ti in t:
            f.write(f"{R * np.sin(ti)},{R * np.cos(ti)},{b * h},{b * h ** 3 / 12}\n")
    kw = dict(E=2000.0, nu=0.4, hinge=(R, -10.0), rigid_from=(R, 0.0), sections=csv,
              out=tmp_path, smooth=0, verbose=False)
    bl = BeamLine.from_csv(csv, kw["E"], kw["nu"])
    q0 = QuickClamp(bl, np.array(kw["hinge"]))
    q0.rigid_from = q0.nearest_band_node(bl.points[-1])
    beam = 0.01 / q0.run(0.01, n_steps=1).force[-1]          # 梁理論柔度（C = 0）
    res = prepare(compliance=1.5 * beam, **kw)
    assert res["C"] > 0
    assert np.isclose(res["beam_compliance"], beam, rtol=1e-6)
    q = load_case(res["toml"])[0]
    d = 0.01
    assert np.isclose(d / q.run(d, n_steps=1).force[-1], 1.5 * beam, rtol=1e-3)


def _box_faces(path, drop_top=False, shift_top=0.0):
    """箱子 [0,10]×[0,10]×[0,5] 的 6 個面（不是實體）寫成 STEP；可拿掉或平移頂面。"""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        v = occ.addBox(0, 0, 0, 10, 10, 5)
        occ.synchronize()
        faces = gmsh.model.getBoundary([(3, v)], oriented=False)
        occ.remove([(3, v)])
        occ.synchronize()
        top = [f for f in faces if abs(gmsh.model.getBoundingBox(*f)[2] - 5) < 1e-3]
        if drop_top or shift_top:
            occ.remove(top)
        if shift_top:
            occ.addRectangle(shift_top, 0, 5, 10, 10)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def test_step_reports_hole_location(tmp_path):
    from fem3d.gmsh_io import CadError, mesh_step

    path = tmp_path / "hole.step"
    _box_faces(path, drop_top=True)
    with pytest.raises(CadError, match=r"(?s)1 處破洞.*中心 \(5\.00, 5\.00, 5\.00\)"):
        mesh_step(path, 2.0)


def test_step_reports_gap(tmp_path):
    from fem3d.gmsh_io import CadError, mesh_step

    path = tmp_path / "gap.step"
    _box_faces(path, shift_top=0.2)
    with pytest.raises(CadError, match=r"2 處破洞") as e:
        mesh_step(path, 2.0)
    assert "x 10.00～10.20" in str(e.value)


def test_step_surfaces_only_are_sewn(tmp_path):
    from fem3d.gmsh_io import mesh_step

    path = tmp_path / "shell.step"
    _box_faces(path)
    with pytest.warns(UserWarning, match="自動縫合"):
        X, conn, _ = mesh_step(path, 2.0)
    assert len(conn) > 0
