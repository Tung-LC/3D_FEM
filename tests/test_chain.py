"""整條半邊機構（fem3d.chain）：AutoSection 讀檔、耳罩兩種模式、頭寬/Hc/角度。"""
import numpy as np
import pytest

from fem3d.chain import ChainSections, Earcup, chain_from_sections, read_params
from fem3d.quick import BeamLine


def _params_csv(path, enc="utf-16"):
    """人工的 Creo 參數表：直梁 5 元素 + 轉軸、耳墊兩點。"""
    xs = [-0.5, 10, 20, 30, 40, 50]
    ys = [0, 0, 0, 0, 0, 0]
    xs += [55, 45, 45]           # 28 轉軸、29 耳墊、30 耳墊 2（29→30 垂直）
    ys += [-30, -30, -10]
    rows = ["名稱,類型,值,指定,存取,來源,描述,受限制,單位數量,單位", "B,實數,1.0,No,鎖定,關係,,,,"]
    rows += [f"AREA{i},實數,{10.0},No,鎖定,關係,,,," for i in range(1, 6)]
    rows += [f"SECTION{i},實數,{20.0},No,鎖定,關係,,,," for i in range(1, 6)]
    rows += [f"X{i},實數,{x},No,鎖定,關係,,,," for i, x in enumerate(xs, 1)]
    rows += [f"Y{i},實數,{y},No,鎖定,關係,,,," for i, y in enumerate(ys, 1)]
    path.write_bytes(("\r\n".join(rows) + "\r\n").encode(enc))
    return path


@pytest.mark.parametrize("enc", ["utf-16", "utf-8-sig", "cp950"])
def test_read_autosection(tmp_path, enc):
    p = _params_csv(tmp_path / "a.csv", enc)
    assert read_params(p)["AREA3"] == 10.0
    sec = ChainSections.from_csv(p)
    assert sec.n_flex == 5 and len(sec.points) == 9
    assert sec.points[0, 0] == 0.0 and sec.x_shift == -0.5      # 平移使 x1 = 0
    assert np.isclose(sec.points[-2, 0], 45.5)


def test_autosection_count_mismatch(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("名稱,類型,值\nAREA1,實數,1\nSECTION1,實數,1\nX1,實數,0\nX2,實數,1\n"
                 "Y1,實數,0\nY2,實數,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="點數"):
        ChainSections.from_csv(p)


def test_element_props_per_element():
    P = np.array([[0, 0], [10, 0], [20, 0]], float)
    b = BeamLine.from_elements(P, [100.0, 200.0], 0.3, A=[1.0, 2.0], I_bend=[3.0, 4.0])
    p = b.element_props()
    assert np.allclose(p["EA"], [100.0, 400.0]) and np.allclose(p["EIy"], [300.0, 800.0])
    # with_top 會在前面補一個元素（複製第一個元素的值）
    b2 = BeamLine.from_elements(P + [1, 0], [100.0, 200.0], 0.3, A=[1.0, 2.0],
                                I_bend=[3.0, 4.0]).with_top()
    assert np.allclose(b2.element_props()["EA"], [100.0, 100.0, 400.0])


def test_earcup_flat_and_angle():
    cup = Earcup([10, 0], [0, 0], [5, 5])          # 29→30 45° → 需轉 +45°
    assert np.isclose(np.degrees(cup.flat_angle), 45.0)
    pts = cup.points(cup.pivot)
    assert np.isclose(Earcup.angle(pts), 0.0)      # 壓平後垂直
    assert np.isclose(pts[1, 0], 10 - 10 / np.sqrt(2))
    locked = Earcup([10, 0], [0, 0], [5, 5], locked=True)
    assert np.isclose(Earcup.angle(locked.points(locked.pad)), -45.0)


def _chain(tmp_path, locked):
    sec = ChainSections.from_csv(_params_csv(tmp_path / "c.csv"))
    return chain_from_sections(sec, 2000.0, 0.38, locked=locked, pad_t=10, pad_comp=0.2,
                               hc_offset=1.0)


@pytest.mark.parametrize("locked", [False, True])
def test_chain_width_hc(tmp_path, locked):
    q = _chain(tmp_path, locked)
    assert np.isclose(q.width0, 2 * (45.5 + 2.0))       # 29→30 已垂直：兩種模式初始相同
    r = q.run(q.width0 + 4.0, n_steps=4)
    assert np.isclose(r.width[-1], q.width0 + 4.0)
    assert r.force[-1] > 0
    assert np.isclose(r.hc[0], 0 - (-30) - 1.0)          # max y − y29 − offset
    if locked:
        assert abs(r.cup_angle[-1]) > 0.1                # 鎖定：耳罩跟著鏈末端轉
    else:
        assert np.allclose(r.cup_angle, 0.0)             # 轉軸可轉：耳墊保持垂直


def test_free_softer_than_locked_moment(tmp_path):
    """free：轉軸只傳水平力；locked：力在耳墊點 → 力臂不同，兩者的夾持力不同但同量級。"""
    f = _chain(tmp_path, False).run(_chain(tmp_path, False).width0 + 4, n_steps=2).force[-1]
    lk = _chain(tmp_path, True).run(_chain(tmp_path, True).width0 + 4, n_steps=2).force[-1]
    assert f > 0 and lk > 0 and 0.2 < f / lk < 5


# =============================================================================
# STEP（多零件）→ 校正 C（需要 gmsh）
# =============================================================================
def _l_bar_step(path):
    """右半邊 L 形桿（上方向 Z）：水平段 + 垂直腳（兩個零件）+ 不參與的「耳罩」方塊。"""
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        occ.addBox(-2, -3, -1.5, 43.5, 6, 3)          # 水平段（跨過對稱面 2 mm，會被切掉）
        occ.addBox(38.5, -3, -31.5, 3, 6, 30)         # 垂直腳
        occ.addBox(50, -10, -60, 20, 20, 20)          # 耳罩（不選）
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _l_bar_csv(path):
    xs = [0, 5, 10, 15, 20, 25, 30, 35, 40, 40, 40, 40, 40, 40, 40]
    ys = [0, 0, 0, 0, 0, 0, 0, 0, 0, -5, -10, -15, -20, -25, -30]
    xs += [60, 45, 45]
    ys += [-45, -45, -30]
    n = len(xs) - 4
    rows = ["名稱,類型,值"]
    rows += [f"AREA{i},實數,18.0" for i in range(1, n + 1)]
    rows += [f"SECTION{i},實數,13.5" for i in range(1, n + 1)]
    rows += [f"X{i},實數,{x}" for i, x in enumerate(xs, 1)]
    rows += [f"Y{i},實數,{y}" for i, y in enumerate(ys, 1)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_prepare_chain_step(tmp_path):
    from fem3d.chain import load_chain_case
    from fem3d.gmsh_io import step_bodies
    from fem3d.prepare_chain import prepare_chain

    step = _l_bar_step(tmp_path / "l.step")
    assert len(step_bodies(step)) == 3
    csv_ = _l_bar_csv(tmp_path / "l.csv")
    r = prepare_chain(csv_, 2000.0, 0.3, step=step, bodies=[0, 1], body_E=[2000.0, 2000.0],
                      mesh_size=1.2, up="z", pad_t=5, pad_comp=0.2, target_width=112,
                      out=tmp_path / "case", verbose=False)
    # 實心矩形桿：梁理論和實體應該接近（剪切、角落讓實體稍軟）
    assert 0.9 < r["compliance"] / r["beam_compliance"] < 1.6
    assert r["C"] >= 0 and (tmp_path / "case" / "chain_surface.npz").exists()
    q, W, steps = load_chain_case(r["toml"])
    assert r["width0"] == pytest.approx(2 * (45 + 1))     # 耳墊 x = 45、5 mm × 20%
    assert W == 112 and q.band.curl_C == pytest.approx(r["C"], rel=1e-5)
    res = q.run(W, n_steps=4)
    assert res.force[-1] > 0 and np.isclose(res.width[-1], 112)


def test_prepare_chain_body_E(tmp_path):
    """垂直腳 E 加大 → 實體柔度變小（逐零件 E 有作用）。"""
    from fem3d.prepare_chain import prepare_chain

    step = _l_bar_step(tmp_path / "l.step")
    csv_ = _l_bar_csv(tmp_path / "l.csv")
    kw = dict(step=step, bodies=[0, 1], mesh_size=1.5, up="z", verbose=False)
    a = prepare_chain(csv_, 2000.0, 0.3, body_E=[2000, 2000], out=tmp_path / "a", **kw)
    b = prepare_chain(csv_, 2000.0, 0.3, body_E=[2000, 20000], out=tmp_path / "b", **kw)
    assert b["compliance"] < 0.9 * a["compliance"]


def test_alignment_check():
    from fem3d.prepare_chain import check_alignment

    X = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], float)
    check_alignment(np.array([[0, 0.5], [10, 0.2]]), X)
    with pytest.raises(ValueError, match="對不上"):
        check_alignment(np.array([[0, 30], [10, 40]]), X)


def test_prepare_chain_floating_body(tmp_path):
    """耳罩方塊沒有接到頭帶 → 勾了它要明確報錯（不能算出奇異矩陣的結果）。"""
    from fem3d.prepare_chain import prepare_chain

    step = _l_bar_step(tmp_path / "l.step")
    csv_ = _l_bar_csv(tmp_path / "l.csv")
    with pytest.raises(ValueError, match="浮動"):
        prepare_chain(csv_, 2000.0, 0.3, step=step, bodies=[0, 1, 2], mesh_size=2.0, up="z",
                      out=tmp_path / "c", verbose=False)


def test_step_surface_shifted(tmp_path):
    """外觀零件的表面網格（含平移 x0；只選一部分零件）。"""
    from fem3d.gmsh_io import step_surface

    step = _l_bar_step(tmp_path / "l.step")
    xyz, tri = step_surface(step, [2], x0=-5.0)
    assert len(tri) > 0
    assert np.isclose(xyz[:, 0].min(), 55.0, atol=1e-6)       # 方塊 x 50..70 平移 +5


# =============================================================================
# 耳墊接觸（平板壓一排只受壓的彈簧，鎖定轉軸）
# =============================================================================
def test_rigid_pad_contact_tangent():
    """RigidPadContact 的切線勁度 = 內力的數值微分（含力臂隨轉動改變的幾何項）。"""
    from fem3d.contact import RigidPadContact
    from fem3d.core import Model
    from fem3d.rotations import exp_so3

    m = Model(np.array([[10.0, 0, 0], [20.0, 0, 0]]), 6)
    pts = np.array([[8.0, -5.0], [9.0, 3.0], [8.5, 8.0]])
    c = RigidPadContact(1, pts, [20.0, 0.0], [5, 0, 0], [12, 0, 0], [1, 0, 0],
                        [3.0, 5.0, 2.0], smooth=0.05)
    x = m.nodes.copy()
    x[1] += [0.3, -0.2, 0]
    R = np.tile(np.eye(3), (2, 1, 1))
    R[1] = exp_so3(np.array([0, 0, 0.2]))
    f0, (r, cc, v) = c.force_tangent(x, 0.6, m, R)
    K = np.zeros((12, 12))
    np.add.at(K, (r, cc), v)
    idx = [6, 7, 11]
    h = 1e-6
    for j, d in enumerate(idx):
        xp, Rp = x.copy(), R.copy()
        if d < 9:
            xp[1, d - 6] += h
        else:
            Rp[1] = exp_so3(np.array([0, 0, h])) @ R[1]
        f1, _ = c.force_tangent(xp, 0.6, m, Rp)
        assert np.allclose((f1 - f0)[idx] / h, K[np.ix_(idx, [d])].ravel(), rtol=1e-4, atol=1e-6)


def test_foam_pad_from_box():
    """方塊耳墊（厚 10，面向 −x）：只取朝頭的面，面積、厚度正確。"""
    from fem3d.chain import FoamPad

    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addBox(40, -40, -10, 10, 30, 20)       # x 40..50（朝頭的面 x = 40）、y −40..−10
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0)
        gmsh.model.mesh.generate(2)
        _, xyz, _ = gmsh.model.mesh.getNodes()
        _, nt = gmsh.model.mesh.getElementsByType(2)
        xyz = xyz.reshape(-1, 3)
        tri = (nt.astype(int) - 1).reshape(-1, 3)
    finally:
        gmsh.finalize()
    cup = Earcup([60, -25], [40, -35], [40, -15], locked=True)
    pad = FoamPad.from_surface(xyz, tri, cup)
    assert np.allclose(pad.points[:, 0], 40.0, atol=1e-6)
    assert pad.area.sum() == pytest.approx(30 * 20, rel=1e-6)
    assert np.allclose(pad.thickness, 10.0, atol=1e-6)


def test_pad_single_point_equals_point_load(tmp_path):
    """耳墊只有點 29 一個很硬的彈簧 → 和「力加在點 29」（同 Excel 鎖定）相同。"""
    from fem3d.chain import FoamPad

    sec = ChainSections.from_csv(_params_csv(tmp_path / "c.csv"))
    q0 = chain_from_sections(sec, 2000.0, 0.38, locked=True)
    W = q0.width0 + 4.0
    r0 = q0.run(W, n_steps=4)
    q1 = chain_from_sections(sec, 2000.0, 0.38, locked=True)
    q1.pad = FoamPad(q1.cup.pad[None], np.array([100.0]), np.array([1.0]))
    q1.foam_E = 1e4                                     # k = 1e6 N/mm → 穿入量可忽略
    r1 = q1.run(W, n_steps=4)
    assert q1.width0 == pytest.approx(q0.width0)
    assert r1.force[-1] == pytest.approx(r0.force[-1], rel=2e-3)


def test_pad_edge_contact_lower_force(tmp_path):
    """耳墊面下緣先碰到（耳罩上緣往外傾）→ 力臂較長 → 夾持力比「力加在點 29」小。"""
    from fem3d.chain import FoamPad

    sec = ChainSections.from_csv(_params_csv(tmp_path / "c.csv"))
    q = chain_from_sections(sec, 2000.0, 0.38, locked=True)
    q.cup.pad2 = q.cup.pad + [5.0, 20.0]                # 29→30 往外傾
    s = np.linspace(-1.0, 1.0, 11)[:, None]
    pts = q.cup.pad + s * [5.0, 20.0]                   # 面上 11 點，下緣在 29 之下
    q.pad = FoamPad(pts, np.full(11, 20.0), np.full(11, 10.0))
    q.foam_E = 1.0
    W = q.width0 + 6.0
    r = q.run(W, n_steps=6)
    q2 = chain_from_sections(sec, 2000.0, 0.38, locked=True)
    q2.cup.pad2 = q.cup.pad2
    r2 = q2.run(q2.width0 + 6.0, n_steps=6)
    assert 0 < r.force[-1] < r2.force[-1]
    assert r.pressure_center[-1] < 0.3                  # 壓力集中在下緣
