"""步驟 1（每個設計做一次）：頭戴網格 → 中心線 CSV + 校正後的 C → quick 輸入檔。

    python -m fem3d.prepare 頭戴.k --part 11 --E 1500 --nu 0.4 --yield 60 \\
        --hinge 45 95 --rigid-from 82.6 162.4 --target-opening 150 --out case/

接著（步驟 2，RD 日常使用）：
    python -m fem3d.quick case/headband.toml

=============================================================================
流程
=============================================================================
1. 讀網格（LS-DYNA .k 或 meshio 格式），只取四面體，轉成 Tet10（fem3d.meshfile）
   必須是右半邊（x ≥ 0）、對稱面在 x = 0；座標 X = 左右、Y = 上（--up z 可轉換）
2. 抽中心線與各站斷面性質，平滑 → <name>.csv（fem3d.mesh_section）
3. 線性 Tet10：剛體區（中心線上 rigid_from 之後）三種剛體運動 → 轉軸處水平力的柔度
   （fem3d.calibrate.clamp_compliance_solid）
4. 找 φ(κ) = 1/(1 + Cκ²) 的 C，讓梁模型的線性柔度和實體相同（fem3d.calibrate.curl_C_for_clamp）
5. 寫出 <name>.toml（含 curl_C）

網格要求：Tet10（或 Tet4，會自動加中點；Tet4 原本的網格最好夠細，厚度方向 ≥ 2 層）。
網格需要包含會影響勁度的細節（肋、開孔）：這些正是梁理論抓不到、要靠實體校正的部分。
=============================================================================
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .calibrate import clamp_compliance_solid, curl_C_for_clamp
from .mesh_section import centerline_from_mesh, project, smooth_polyline, write_csv
from .surface import save_surface
from .meshfile import load_tet_mesh
from .quick import BeamLine, QuickClamp


def prepare(E, nu, hinge, rigid_from=None, mesh=None, sections=None, compliance=None, out=".",
            name="headband", part=None, up="y", mesh_size=None, yield_strength=None, ds=3.0,
            smooth=2, load=None, verbose=True, x0=0.0):
    """回傳 dict（C、固定 φ、柔度、輸出檔路徑）。load：{"spread": ..} 或 {"target_opening": ..}。

    斷面來源：sections = CSV（x, y + A, I_bend[, I_lat, c]，例如 Creo autosection 匯出），
              否則由 mesh 自動抽出。
    柔度來源：compliance = 外部 FEA 算出的「轉軸處水平力柔度」mm/N（例如 Creo Simulate），
              否則由 mesh 做線性 Tet10 計算。
    smooth：中心線座標 5 點移動平均次數（肋、開孔讓各站形心跳動；曲率對雜訊很敏感）。
    rigid_from：沿中心線這一點以後視為剛體；None = 頭戴末端（頭戴末端到轉軸是剛性臂）。
    x0、up：原始座標中對稱面的 x、上方向（見 fem3d.cadframe）；hinge、rigid_from 是模型座標。
    有網格時另存外表面 <name>_surface.npz（介面畫變形實體用）。
    """
    t0 = time.time()
    if mesh is None and (sections is None or compliance is None):
        raise ValueError("沒有網格時，sections 與 compliance 都必須給")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X = conn = None
    if mesh is not None:
        X, conn = load_tet_mesh(mesh, part=part, up=up, size=mesh_size, x0=x0)
        if X[:, 0].min() < -1e-6 * np.ptp(X, axis=0).max():
            raise ValueError("網格有 x < 0 的部分：請只給右半邊（x ≥ 0），對稱面在 x = 0")
        if verbose:
            print(f"網格：{len(X)} 節點、{len(conn)} Tet10")

    if sections is not None:
        b0 = BeamLine.from_csv(sections, E, nu)
        sec = dict(points=smooth_polyline(b0.points, smooth), A=b0.A, I_bend=b0.I_bend,
                   I_lat=b0.I_lat, c=b0.c)
        source = Path(sections).name
    else:
        sec = centerline_from_mesh(X, conn, ds=ds, smooth=smooth)
        source = Path(mesh).name
    csv_path = out / f"{name}.csv"
    write_csv(csv_path, sec)
    P = sec["points"]
    if verbose:
        print(f"中心線（{source}）：{len(P)} 站，從 ({P[0, 0]:.1f}, {P[0, 1]:.1f}) "
              f"到 ({P[-1, 0]:.1f}, {P[-1, 1]:.1f})")

    hinge = np.asarray(hinge, float)
    if rigid_from is None:
        i_r = len(P) - 1
    else:
        rf = np.asarray(rigid_from, float)
        i_r = int(np.argmin(np.linalg.norm(P[:, :2] - rf[:2], axis=1)))
    surf = None
    if X is not None:
        surf = out / f"{name}_surface.npz"
        n_tri = save_surface(surf, X, conn)
        if verbose:
            print(f"外表面：{n_tri} 個三角形（畫變形實體用）")
    if compliance is None:
        s_station = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        s_nodes, _ = project(P, X * [1, 1, 0])
        rigid = np.where(s_nodes >= s_station[i_r])[0]
        top_point = (0.0, P[0, 1], X[:, 2].mean())
        comp, _ = clamp_compliance_solid(X, conn, E, nu, rigid, hinge, top_point, verbose=verbose)
        comp_src = "線性 Tet10（" + Path(mesh).name + "）"
    else:
        comp = float(compliance)
        comp_src = "外部輸入"

    def make(C):
        bl = BeamLine.from_arrays(P, E, nu, A=sec["A"], I_bend=sec["I_bend"], I_lat=sec["I_lat"],
                                  c=sec["c"], yield_strength=yield_strength, curl_C=C)
        q = QuickClamp(bl, hinge[:2])
        q.rigid_from = q.nearest_band_node(P[i_r])
        return q

    f_beam = make(0.0).run(0.01, n_steps=1).force[-1] / 0.01
    C, phi_const = curl_C_for_clamp(make, comp)
    if verbose:
        print(f"轉軸水平力柔度：實體 {comp:.4g} mm/N（{comp_src}）；梁理論 {1 / f_beam:.4g} mm/N "
              f"（梁理論高估勁度 {comp * f_beam:.2f} 倍）")
        print(f"校正：C = {C:.5g} mm²（固定 φ 的話 = {phi_const:.3f}，只供參考）")

    load = load or {"spread": 20.0}
    toml = out / f"{name}.toml"
    load_line = "\n".join(f"{k} = {v}" for k, v in load.items())
    toml.write_text(f"""# 由 fem3d.prepare 產生（斷面：{source}）
# 轉軸水平力柔度：實體 {comp:.5g} mm/N（{comp_src}），梁理論 {1 / f_beam:.5g} mm/N

[headband]
centerline = "{csv_path.name}"
E = {E}
nu = {nu}
{f"yield = {yield_strength}" if yield_strength else "# yield = "}
curl_C = {C:.6g}              # φ(κ) = 1/(1 + C κ²)，由線性實體校正
{f"rigid_from = [{P[i_r, 0]:.3f}, {P[i_r, 1]:.3f}]" if rigid_from is not None else "# rigid_from：未指定 = 頭戴末端"}
{f'surface = "{surf.name}"' if surf else ""}

[hinge]
point = [{hinge[0]}, {hinge[1]}]

[load]
{load_line}
steps = 20

[cad]                          # 原始 CAD 座標（介面顯示用）：模型 x = |CAD x − x0|
up = "{up}"
x0 = {x0}
""", encoding="utf-8")
    if verbose:
        print(f"輸出：{csv_path}、{toml}（{time.time() - t0:.0f} s）")
    return dict(C=C, phi_const=phi_const, compliance=comp, beam_compliance=1 / f_beam,
                csv=csv_path, toml=toml, surface=surf)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fem3d.prepare",
                                 description="頭戴（網格/STEP/斷面 CSV）→ 校正 C → quick 輸入檔")
    ap.add_argument("mesh", nargs="?", help="頭戴半模型：LS-DYNA .k、STEP（.stp）、或 .msh/.inp/.vtu")
    ap.add_argument("--sections", help="斷面 CSV（x, y, A, I_bend[, I_lat, c]），例如 Creo autosection")
    ap.add_argument("--compliance", type=float, help="外部 FEA 的轉軸水平力柔度 mm/N（有網格時可省略）")
    ap.add_argument("--part", type=int, nargs="*", help="LS-DYNA part id（頭戴）")
    ap.add_argument("--mesh-size", type=float, help="STEP 的網格尺寸 mm（建議 ≤ 最薄處厚度）")
    ap.add_argument("--E", type=float, required=True)
    ap.add_argument("--nu", type=float, required=True)
    ap.add_argument("--yield", dest="yld", type=float)
    ap.add_argument("--hinge", type=float, nargs=2, required=True, metavar=("X", "Y"),
                    help="耳罩轉軸位置")
    ap.add_argument("--rigid-from", type=float, nargs=2, metavar=("X", "Y"),
                    help="這一點以後（沿中心線）視為剛體：滑塊、鎖螺絲區（預設：頭戴末端）")
    ap.add_argument("--x0", type=float, default=0.0, help="原始座標中對稱面的 x")
    ap.add_argument("--up", default="y", choices=["y", "z"])
    ap.add_argument("--ds", type=float, default=3.0, help="由網格抽中心線時的分站間距 mm")
    ap.add_argument("--smooth", type=int, default=2, help="中心線平滑次數（0 = 不平滑）")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--spread", type=float, help="每側在轉軸處的撐開量")
    g.add_argument("--target-opening", type=float, help="左右轉軸目標距離")
    ap.add_argument("--out", default=".")
    ap.add_argument("--name", default="headband")
    a = ap.parse_args(argv)
    if a.mesh is None and (a.sections is None or a.compliance is None):
        ap.error("請給網格/STEP，或同時給 --sections 與 --compliance")
    load = {"target_opening": a.target_opening} if a.target_opening else {"spread": a.spread or 20.0}
    from .gmsh_io import CadError

    try:
        prepare(a.E, a.nu, a.hinge, a.rigid_from, mesh=a.mesh, sections=a.sections,
                compliance=a.compliance, out=a.out, name=a.name, part=a.part, up=a.up,
                mesh_size=a.mesh_size, yield_strength=a.yld, ds=a.ds, smooth=a.smooth, load=load,
                x0=a.x0)
    except CadError as e:                            # 破面等：只印位置，不印 traceback
        print(f"\n[CAD 幾何問題]\n{e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
