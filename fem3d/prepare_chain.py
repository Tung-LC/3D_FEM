"""整條半邊機構的步驟 1：Creo AutoSection CSV + STEP → 校正 C → chain 輸入檔。

    python -m fem3d.prepare_chain hdt863.csv --step HDT863.stp --bodies 0 1 --body-E 2400 2400 \\
        --nu 0.38 --mesh-size 1.5 --pad-thickness 15 --pad-compression 16 --target-width 150

接著（步驟 2）：python -m fem3d.chain out/chain.toml

=============================================================================
流程
=============================================================================
1. 讀 AutoSection CSV（點 1..n、AREA、SECTION）→ 鏈（fem3d.chain.ChainSections）
   模型座標：x = 原始 X − X1（點 1 在對稱面），y = 原始 Y。
2. STEP：只取「會變形的零件」（頭帶、外蓋…；耳殼、耳墊不要選），每個零件一個 E。
   和 CSV 同一個座標系：STEP 先平移 −X1、切成右半邊，上方向（up）轉成模型 Y。
   檢查：鏈上各點到實體的距離（中位數 > 5 mm → 座標系不一致，停止）。
3. 剛體區：實體節點投影到鏈的折線上，超過點 n-3（鏈末端，耳罩安裝處）的部分
   （或末端往回 rigid_len mm 內）視為剛體；施力點 = 轉軸 28（free）或耳墊 29（locked）。
4. 線性 Tet10（逐零件 E）→ 施力點只有水平力時的柔度（fem3d.calibrate.clamp_compliance_solid）
5. 找 C 使鏈模型（逐元素 E、A、I，同 Excel）的線性柔度 = 實體柔度
6. 輸出：<name>_sections.csv（CSV 複本）、<name>_surface.npz（外表面，畫變形實體）、<name>.toml

沒有 STEP 時可直接給 compliance（外部 FEA 的施力點水平柔度），或 C = 0（純梁理論，同 Excel）。
=============================================================================
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .cadframe import CadFrame
from .calibrate import clamp_compliance_solid, curl_C_for_clamp
from .chain import ChainSections, chain_from_sections
from .mesh_section import project
from .surface import save_surface


def _fmt_list(v):
    v = np.atleast_1d(np.asarray(v, float))
    return f"{v[0]:g}" if np.all(v == v[0]) else "[" + ", ".join(f"{x:g}" for x in v) + "]"


def save_cup_surface(path, step, bodies, x_shift, up, max_tri=20000):
    """耳殼、耳墊等外觀零件 → 表面三角形（模型座標，右半邊）存 .npz；失敗回傳 None。"""
    from .gmsh_io import step_surface
    from .surface import decimate

    try:
        xyz, tri = step_surface(step, bodies, x_shift)
    except Exception:                                # noqa: BLE001  只是外觀，失敗就不畫
        return None
    if len(tri) == 0:
        return None
    q = xyz if up == "y" else np.column_stack([xyz[:, 0], xyz[:, 2], -xyz[:, 1]])
    tri = tri[(q[tri, 0] >= 0).all(axis=1)]          # 只留右半邊（不取絕對值，避免左右疊在一起）
    if len(tri) == 0:
        return None
    q, tri = decimate(q, tri, max_tri)
    np.savez_compressed(path, xyz=q.astype(np.float32), tri=tri.astype(np.int32))
    return Path(path)


def is_pad_name(name):
    import re

    return re.search(r"CUSHION|PAD|FOAM", name, re.I) is not None


def save_pad(path, step, bodies, x_shift, up, cup, n_size=120):
    """耳墊零件 → 朝頭的面上的彈簧點（fem3d.chain.FoamPad）存 .npz；失敗回傳 None。"""
    from .chain import FoamPad
    from .gmsh_io import step_surface

    try:
        xyz, tri = step_surface(step, bodies, x_shift, n_size=n_size)
        q = xyz if up == "y" else np.column_stack([xyz[:, 0], xyz[:, 2], -xyz[:, 1]])
        FoamPad.from_surface(q, tri, cup).save(path)
    except Exception as e:                           # noqa: BLE001
        print(f"注意：耳墊接觸面抽不出來（{e}），鎖定轉軸時改成力加在點 29")
        return None
    return Path(path)


def check_connected(X, conn, body, rigid, names):
    """每塊相連的實體都要接到對稱面（x = 0）或剛體區，否則是浮動的零件（勁度矩陣奇異）。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    c = np.asarray(conn)[:, :4]
    i = np.repeat(c[:, 0], 3)
    j = c[:, 1:].ravel()
    n = len(X)
    _, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)),
                                  directed=False)
    tol = 1e-6 * max(np.ptp(X, axis=0).max(), 1.0)
    ok = set(lab[np.abs(X[:, 0]) < tol]) | set(lab[np.asarray(rigid, int)])
    bad = sorted(set(lab[c[:, 0]]) - ok)
    if bad:
        el_lab = lab[c[:, 0]]
        bodies = sorted({int(b) for b in body[np.isin(el_lab, bad)]})
        raise ValueError("這些零件沒有和頭帶（對稱面或末端）連在一起，是浮動的："
                         + "、".join(names[b] if 0 <= b < len(names) else str(b) for b in bodies)
                         + "。請取消勾選（耳殼、耳墊不要勾），或確認零件之間沒有縫隙")


def check_alignment(P, X, tol=5.0):
    """鏈上的點（模型 x, y）到實體節點（只看 x, y 投影）的距離；中位數 > tol → ValueError。"""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(X[:, :2]).query(P[:, :2])
    if np.median(d) > tol:
        raise ValueError(
            f"AutoSection 的點和 STEP 實體對不上（點到實體距離中位數 {np.median(d):.1f} mm，"
            f"最大 {d.max():.1f} mm）：請確認 Creo 匯出 CSV 與 STEP 用同一個座標系，"
            "以及上方向設定（up）是否正確")
    return d


def _cut_plane(P, s_cut, snap=0.0):
    """折線 P 上弧長 s_cut 的點與切線（模型座標 x, y）；切線和座標軸夾角 < snap 度時對齊軸。"""
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s0 = np.r_[0, np.cumsum(L)]
    k = int(np.clip(np.searchsorted(s0, s_cut) - 1, 0, len(L) - 1))
    t = (P[k + 1] - P[k]) / L[k]
    pc = P[k] + (s_cut - s0[k]) * t
    i = int(np.argmax(np.abs(t)))
    if np.degrees(np.arccos(min(abs(t[i]), 1.0))) < snap:
        t = np.zeros(2)
        t[i] = np.sign((P[k + 1] - P[k])[i])
    return pc, t


def mesh_chain(step, P, x_shift, bodies, size, up="z", rigid_len=0.0, verbose=True,
               auto_margin=10.0, snap=20.0):
    """STEP → 半模型 Tet10（模型座標），在剛體區起點切掉後面的幾何；回傳
    (X, conn, body, 剛體節點, 實際剛體區長度)。

    剛體區起點 = 鏈末端往回 rigid_len（沿鏈）。切面上的節點 = 剛體節點。
    切面法向 = 鏈在該處的切線；和 X 或上方向夾角 < snap 度時對齊座標軸（布林運算比較不會產生碎面）。
    網格失敗且問題位置全在末端 auto_margin mm 內 → 自動把切面往前移（破洞前 1 mm，至少 1.5 mm）
    再試，最多 3 次（印出警告）。
    """
    from .gmsh_io import CadError, mesh_step

    P = np.asarray(P, float)[:, :2]
    s_end = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    to_model = CadFrame(up, 0.0).to_model
    half_w = 0.5 * float(np.ptp(P, axis=0).max())

    def cad(v):                                          # 模型 (x, y) → 平移後 CAD 座標
        return (v[0], 0.0, v[1]) if up == "z" else (v[0], v[1], 0.0)

    for attempt in range(4):
        pc, t = _cut_plane(P, s_end - rigid_len, snap)
        try:
            X, conn, _, body = mesh_step(step, size, half=True, x0=x_shift, bodies=bodies,
                                         cut=(cad(pc), cad(t), half_w))
            break
        except CadError as e:
            boxes = getattr(e, "primary", None) or e.boxes
            if attempt == 3 or not boxes:
                raise
            ctr = np.array([[(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2]
                            for b in boxes])
            q = CadFrame(up, x_shift).to_model(ctr)
            s_hole, _ = project(np.column_stack([P, np.zeros(len(P))]), q * [1, 1, 0])
            if s_hole.min() < s_end - auto_margin:
                raise
            new = max(rigid_len + 1.5, s_end - s_hole.min() + 1.0)
            if new > auto_margin + 2.0:
                raise
            if verbose:
                print(f"注意：頭帶末端附近網格失敗（距末端 {s_end - s_hole.min():.1f} mm 內）："
                      f"剛體區自動加長到 {new:.1f} mm、切掉後面的幾何再劃網格。\n{e}")
            rigid_len = new
    X = to_model(X)
    pc, t = _cut_plane(P, s_end - rigid_len, snap)
    dist = (X[:, :2] - pc) @ t
    lat = np.linalg.norm((X[:, :2] - pc) - dist[:, None] * t, axis=1)
    rigid = np.where((np.abs(dist) <= 1e-3 * size) & (lat < half_w - 1e-6))[0]   # 切面上的節點
    if len(rigid) < 3:
        raise ValueError(f"剛體區起點（鏈末端往回 {rigid_len:.1f} mm）只找到 {len(rigid)} 個實體節點："
                         "請確認 STEP 有包含頭帶末端（耳罩安裝處），或加大剛體區長度")
    return X, conn, body, rigid, rigid_len


def prepare_chain(sections, E, nu, *, step=None, bodies=None, body_E=None, compliance=None,
                  calibrate=True, mesh_size=1.5, up="z", rigid_len=0.0, locked=False, pad_t=0.0,
                  pad_comp=0.0, hc_offset=0.0, yield_strength=None, target_width=None, steps=20,
                  out=".", name="chain", verbose=True, c_prefix=None, cup_bodies=None,
                  pad_bodies=None, foam_E=0.1):
    """回傳 dict（C、柔度、輸出檔路徑…）。

    E      : 鏈的逐元素 E（純量或長度 = 可變形元素數）
    bodies : STEP 中會變形的零件編號（fem3d.gmsh_io.step_bodies 的順序）；body_E：各零件的 E
    pad_comp：壓縮率（0.16 = 16%）
    cup_bodies：只畫外觀的零件（耳殼、耳墊；跟著耳罩剛體運動）；None = 沒選的其他零件
    pad_bodies：耳墊零件（抽出朝頭的面當接觸彈簧，鎖定轉軸時使用）；None = 名稱有
                CUSHION / PAD / FOAM 的零件；foam_E：泡棉 E [MPa]（0 = 不用耳墊接觸）
    calibrate=False 或沒有 STEP/compliance → C = 0（純梁理論，同 Excel）
    """
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sec = ChainSections.from_csv(sections, c_prefix)
    sec_copy = out / f"{name}_sections.csv"
    if Path(sections).resolve() != sec_copy.resolve():
        shutil.copyfile(sections, sec_copy)
    E = np.atleast_1d(np.asarray(E, float))
    if len(E) not in (1, sec.n_flex):
        raise ValueError(f"E 有 {len(E)} 個值，應為 1 個或 {sec.n_flex} 個")
    E_toml = E[0] if len(E) == 1 else E

    def make(C):
        return chain_from_sections(sec, E_toml, nu, locked=locked, pad_t=pad_t, pad_comp=pad_comp,
                                   hc_offset=hc_offset, yield_strength=yield_strength, curl_C=C)

    q0 = make(0.0)
    P = q0.band.points
    if verbose:
        print(f"AutoSection：{len(sec.points)} 點、{sec.n_flex} 個可變形元素；"
              f"施力點 = {'耳墊點（鎖定轉軸）' if locked else '轉軸'} "
              f"({q0.cup.load_point[0]:.2f}, {q0.cup.load_point[1]:.2f})；初始頭寬 {q0.width0:.1f} mm")

    surf, cup_surf, pad_file, comp, comp_src = None, None, None, None, "無（純梁理論）"
    if step is not None:                             # 網格：畫變形實體用；沒給柔度時也用來校正
        from .gmsh_io import step_bodies

        names = [b["name"] for b in step_bodies(step)]
        if bodies is None:
            bodies = list(range(len(names)))
        bodies = [int(b) for b in bodies]
        bE = np.broadcast_to(np.asarray(body_E if body_E is not None else E[0], float),
                             (len(bodies),))
        X, conn, body, rigid, rigid_len = mesh_chain(step, P, sec.x_shift, bodies, mesh_size, up,
                                                     rigid_len, verbose)
        check_connected(X, conn, body, rigid, names)
        lut = np.zeros(max(bodies) + 1)
        lut[bodies] = bE
        Ee = lut[body]
        if verbose:
            print(f"STEP：{', '.join(names[b] for b in bodies)} → {len(X)} 節點、{len(conn)} Tet10")
        d = check_alignment(P, X)
        if verbose:
            print(f"  鏈上各點到實體：中位數 {np.median(d):.2f} mm、最大 {d.max():.2f} mm")
        surf = out / f"{name}_surface.npz"
        save_surface(surf, X, conn)
        others = [i for i in range(len(names)) if i not in bodies] if cup_bodies is None \
            else [int(b) for b in cup_bodies]
        if others:
            cup_surf = save_cup_surface(out / f"{name}_cup.npz", step, others, sec.x_shift, up)
            if verbose and cup_surf:
                print(f"耳罩外觀：{', '.join(names[b] for b in others)}")
        if pad_bodies is None:
            pad_bodies = [i for i in range(len(names)) if i not in bodies and is_pad_name(names[i])]
        if pad_bodies:
            pad_file = save_pad(out / f"{name}_pad.npz", step, pad_bodies, sec.x_shift, up, q0.cup)
            if verbose and pad_file:
                print(f"耳墊接觸面：{', '.join(names[b] for b in pad_bodies)}")
        if calibrate and compliance is None:
            top_point = (0.0, P[0, 1], X[:, 2].mean())
            comp, _ = clamp_compliance_solid(X, conn, Ee, nu, rigid, q0.cup.load_point,
                                             top_point, verbose=verbose)
            comp_src = (f"線性 Tet10（{Path(step).name}，剛體區從鏈末端往回 {rigid_len:.1f} mm，"
                        f"{len(rigid)} 節點）")
    if compliance is not None:
        comp, comp_src = float(compliance), "外部輸入"

    f_beam = q0.quick().run(0.01, n_steps=1).force[-1] / 0.01
    C, phi_const = 0.0, 1.0
    if comp is not None and calibrate and comp * f_beam <= 1.0:
        if verbose:                                  # C 只能讓梁變軟
            print(f"施力點水平柔度：實體 {comp:.4g} mm/N（{comp_src}）；梁理論 {1 / f_beam:.4g} mm/N"
                  f"——梁理論已經比實體軟 {(1 - comp * f_beam) * 100:.1f}%，不需要斷面折減（C = 0）")
    elif comp is not None and calibrate:
        C, phi_const = curl_C_for_clamp(lambda C: make(C).quick(), comp)
        if verbose:
            print(f"施力點水平柔度：實體 {comp:.4g} mm/N（{comp_src}）；梁理論 {1 / f_beam:.4g} mm/N"
                  f"（梁理論高估勁度 {comp * f_beam:.2f} 倍）")
            print(f"校正：C = {C:.5g} mm²（固定 φ 的話 = {phi_const:.3f}，只供參考）")

    if target_width is None:
        target_width = q0.width0 + 80.0
    toml = out / f"{name}.toml"
    toml.write_text(f"""# 由 fem3d.prepare_chain 產生（斷面：{Path(sections).name}）
# 施力點水平柔度：{'實體 %.5g mm/N（%s）' % (comp, comp_src) if comp else comp_src}，梁理論 {1 / f_beam:.5g} mm/N

[chain]
sections = "{sec_copy.name}"
E = {_fmt_list(E_toml)}         # 逐元素（元素 i：點 i → i+1）
nu = {nu}
{f"yield = {yield_strength}" if yield_strength else "# yield = "}
curl_C = {C:.6g}              # φ(κ) = 1/(1 + C κ²)，由線性實體校正（0 = 純梁理論）
{f'c_prefix = "{c_prefix}"' if c_prefix else ""}
{f'surface = "{surf.name}"' if surf else ""}

[earcup]
mode = "{'locked' if locked else 'free'}"       # free = 轉軸可轉（LS-DYNA）；locked = 鎖定轉軸（Excel 鎖定旋角）
pad_thickness = {pad_t}
pad_compression = {pad_comp * 100:g}  # %
hc_offset = {hc_offset}
{f'surface = "{cup_surf.name}"          # 耳殼、耳墊外觀（剛體）' if cup_surf else ""}
{f'pad = "{pad_file.name}"              # 耳墊朝頭的面（接觸彈簧點）' if pad_file else ""}
foam_E = {foam_E:g}                 # 泡棉 E [MPa]：鎖定轉軸時用平板壓耳墊（0 = 力加在點 29，同 Excel）

[load]
target_width = {target_width:g}
steps = {steps}

[cad]                          # 原始 CAD 座標：模型 x = CAD x − x0
up = "{up}"
x0 = {sec.x_shift}
""", encoding="utf-8")
    if verbose:
        print(f"輸出：{toml}（{time.time() - t0:.0f} s）")
    return dict(C=C, phi_const=phi_const, compliance=comp, beam_compliance=1 / f_beam,
                toml=toml, surface=surf, sections=sec_copy, width0=q0.width0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fem3d.prepare_chain",
                                 description="AutoSection CSV (+ STEP) → 校正 C → chain 輸入檔")
    ap.add_argument("sections", help="Creo AutoSection 參數 CSV（X1..、Y1..、AREA1..、SECTION1..）")
    ap.add_argument("--E", type=float, nargs="+", required=True, help="鏈的 E（1 個或逐元素）")
    ap.add_argument("--nu", type=float, required=True)
    ap.add_argument("--yield", dest="yld", type=float)
    ap.add_argument("--step", help="STEP（和 CSV 同座標系）；用來校正 C")
    ap.add_argument("--bodies", type=int, nargs="*", help="會變形的零件編號（0 起算）")
    ap.add_argument("--body-E", type=float, nargs="*", help="各零件的 E")
    ap.add_argument("--compliance", type=float, help="外部 FEA 的施力點水平柔度 mm/N")
    ap.add_argument("--mesh-size", type=float, default=1.5)
    ap.add_argument("--up", default="z", choices=["y", "z"], help="STEP 的上方向（CSV 的 Y）")
    ap.add_argument("--rigid-len", type=float, default=0.0, help="鏈末端往回多少 mm 也當剛體")
    ap.add_argument("--locked", action="store_true", help="鎖定轉軸（Excel 鎖定旋角）")
    ap.add_argument("--pad-thickness", type=float, default=0.0)
    ap.add_argument("--pad-compression", type=float, default=0.0, help="壓縮率 %%")
    ap.add_argument("--hc-offset", type=float, default=0.0)
    ap.add_argument("--pad-bodies", type=int, nargs="*",
                    help="耳墊零件編號（預設：名稱有 CUSHION/PAD/FOAM 的零件）")
    ap.add_argument("--foam-E", type=float, default=0.1,
                    help="泡棉 E MPa：鎖定轉軸時平板壓耳墊（0 = 力加在點 29，同 Excel）")
    ap.add_argument("--target-width", type=float, help="目標頭寬（開口）mm")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default=".")
    ap.add_argument("--name", default="chain")
    a = ap.parse_args(argv)
    from .gmsh_io import CadError

    try:
        prepare_chain(a.sections, a.E, a.nu, step=a.step, bodies=a.bodies, body_E=a.body_E,
                      compliance=a.compliance, mesh_size=a.mesh_size, up=a.up,
                      rigid_len=a.rigid_len, locked=a.locked, pad_t=a.pad_thickness,
                      pad_comp=a.pad_compression / 100.0, hc_offset=a.hc_offset,
                      yield_strength=a.yld, target_width=a.target_width, steps=a.steps,
                      out=a.out, name=a.name, pad_bodies=a.pad_bodies, foam_E=a.foam_E)
    except CadError as e:
        print(f"\n[CAD 幾何問題]\n{e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"\n[輸入問題] {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
