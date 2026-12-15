"""用 gmsh 把 CAD（STEP）或程式產生的幾何切成四面體網格。

需要：pip install gmsh
（Linux 無桌面環境時可能還需要 libglu1-mesa 等系統套件）

網格回傳格式：
    nodes : (N, 3) 座標，節點編號 0..N-1
    conn  : (ne, 4 或 10) 四面體連接，節點順序與 fem3d.elements.solid 相同
    surfaces : {gmsh 曲面編號: 該曲面上的節點編號陣列}
               用來指定邊界條件（例如「耳罩安裝面」）。曲面編號可以在
               gmsh 圖形介面中打開 STEP 檔，用 Tools → Visibility 查詢。
"""
import re
import warnings
from pathlib import Path

import numpy as np

_TET_TYPE = {1: 4, 2: 11}     # gmsh 元素型別：4 = Tet4, 11 = Tet10


def _extract(order):
    import gmsh

    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = tags.astype(int)
    nodes = coords.reshape(-1, 3)
    index = np.full(tags.max() + 1, -1, dtype=int)
    index[tags] = np.arange(len(tags))

    nen = 4 if order == 1 else 10
    _, node_tags = gmsh.model.mesh.getElementsByType(_TET_TYPE[order])
    conn = index[node_tags.astype(int)].reshape(-1, nen)

    surfaces = {}
    for dim, tag in gmsh.model.getEntities(2):
        stags, _, _ = gmsh.model.mesh.getNodes(dim, tag, includeBoundary=True)
        surfaces[tag] = np.unique(index[stags.astype(int)])

    # 只保留有被四面體用到的節點（去掉幾何建構時多出的點）
    used = np.unique(conn)
    remap = np.full(len(nodes), -1, dtype=int)
    remap[used] = np.arange(len(used))
    surfaces = {k: remap[v][remap[v] >= 0] for k, v in surfaces.items()}
    return nodes[used], remap[conn], surfaces


def _mesh(size, order):
    import gmsh

    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.3)
    gmsh.model.mesh.generate(3)
    if order == 2:
        # 邊中點放在直線上（不貼到彎曲的 CAD 曲面），保證薄壁處不會產生 Jacobian ≤ 0 的元素
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.model.mesh.setOrder(2)
    return _extract(order)


class CadError(ValueError):
    """STEP 幾何有問題（破面、無法劃網格）。訊息內含問題位置（CAD 原始座標，mm）。"""


def _fmt_box(b):
    x0, y0, z0, x1, y1, z1 = b
    c = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    return (f"中心 ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})，範圍 x {x0:.2f}～{x1:.2f}、"
            f"y {y0:.2f}～{y1:.2f}、z {z0:.2f}～{z1:.2f}")


def _open_edges():
    """找「只接一個面」的邊（自由邊 = 破洞或縫的邊界），相連的歸成一組。

    回傳 [(bbox, 總長, 邊數), ...]，依總長由大到小。
    """
    import gmsh

    free = [c for _, c in gmsh.model.getEntities(1)
            if len(gmsh.model.getAdjacencies(1, c)[0]) == 1]
    if not free:
        return []
    pts = {c: set(gmsh.model.getAdjacencies(1, c)[1].tolist()) for c in free}
    groups, seen = [], set()
    for c in free:                                   # 以共用端點把自由邊連成一組
        if c in seen:
            continue
        stack, g = [c], []
        seen.add(c)
        while stack:
            a = stack.pop()
            g.append(a)
            for b in free:
                if b not in seen and pts[a] & pts[b]:
                    seen.add(b)
                    stack.append(b)
        groups.append(g)
    out = []
    for g in groups:
        bb = np.array([gmsh.model.getBoundingBox(1, c) for c in g])
        box = (*bb[:, :3].min(0), *bb[:, 3:].max(0))
        length = sum(gmsh.model.occ.getMass(1, c) for c in g)
        out.append((box, length, len(g)))
    return sorted(out, key=lambda t: -t[1])


def _report_open(path, n_surf):
    groups = _open_edges()
    lines = [f"{Path(path).name}：沒有封閉的實體（{n_surf} 個曲面，0 個實體）。"]
    if groups:
        lines.append(f"找到 {len(groups)} 處破洞/縫（自由邊：只接一個面的邊），依大小排列：")
        for i, (box, L, n) in enumerate(groups[:10], 1):
            lines.append(f"  {i}. 邊界長 {L:.2f} mm（{n} 條邊）：{_fmt_box(box)}")
        if len(groups) > 10:
            lines.append(f"  …另外 {len(groups) - 10} 處")
    else:
        lines.append("沒有找到自由邊：曲面可能是封閉的，但 CAD 沒有輸出成實體（請匯出實體 / solid）。")
    lines.append("座標為 STEP 原始座標（mm）。請在 CAD 修補後重新匯出。")
    return CadError("\n".join(lines))


def _report_mesh_failure(path, err):
    """劃網格失敗：從 gmsh 訊息抓出面的編號、座標，轉成位置。"""
    import gmsh

    msg = str(err)
    lines = [f"{Path(path).name}：劃網格失敗（常見原因：破面、面重疊、極小的面或縫）。",
             "gmsh 訊息：" + "\n    ".join(msg.strip().splitlines()[:12])]
    surfs = sorted({int(t) for t in re.findall(r"[Ss]urface\s+(\d+)", msg)})
    valid = {t for _, t in gmsh.model.getEntities(2)}
    for t in [t for t in surfs if t in valid][:10]:
        lines.append(f"  面 {t}：{_fmt_box(gmsh.model.getBoundingBox(2, t))}")
    num = r"(-?[\d.]+(?:e[-+]?\d+)?)"
    for x, y, z in re.findall(rf"\(\s*{num}\s*,\s*{num}\s*,\s*{num}\s*\)", msg)[:10]:
        lines.append(f"  位置：({float(x):.2f}, {float(y):.2f}, {float(z):.2f})")
    for box, L, n in _open_edges()[:5]:
        lines.append(f"  自由邊（破洞/縫）長 {L:.2f} mm：{_fmt_box(box)}")
    lines.append("座標為 STEP 原始座標（mm）；若有切半，位置仍是原始座標。也可以試著把 --mesh-size 調小。")
    return CadError("\n".join(lines))


def _with_log(err):
    """gmsh 的例外訊息通常很短，細節（面編號、座標）在 log 裡：一起附上。"""
    import gmsh

    log = [m for m in gmsh.logger.get() if m.startswith(("Error", "Warning"))]
    return str(err) + ("\n" + "\n".join(log[-20:]) if log else "")


def mesh_step(path, size, order=2, verbose=False, half=False):
    """讀取 STEP 檔並產生四面體網格。

    size  : 目標網格尺寸（和 CAD 同單位，建議 ≤ 厚度的一半）
    order : 1 = Tet4，2 = Tet10（建議）
    half  : True 時只保留 x ≥ 0 的部分（用一個大盒子做布林交集），對稱面在 x = 0

    幾何有問題時丟出 CadError，訊息列出問題位置：
        沒有實體 → 自由邊（只接一個面的邊 = 破洞、縫）分組後的位置與長度
        劃網格失敗 → gmsh 指出的面、座標
    多個實體（例如分開畫的肋）會先做 fragment，讓接觸面的網格相連。
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", int(verbose))
        gmsh.model.add("cad")
        occ = gmsh.model.occ
        ents = occ.importShapes(str(path))
        occ.synchronize()
        vols = [v for v in ents if v[0] == 3] or gmsh.model.getEntities(3)
        if not vols:
            # 只有曲面：縫合（sew）相鄰的面再試著組成實體；剩下的自由邊才是真正的破洞/縫
            gmsh.model.remove()
            gmsh.model.add("cad")
            gmsh.option.setNumber("Geometry.OCCSewFaces", 1)
            gmsh.option.setNumber("Geometry.OCCMakeSolids", 1)
            ents = occ.importShapes(str(path))
            occ.synchronize()
            vols = gmsh.model.getEntities(3)
            if not vols:
                raise _report_open(path, len(gmsh.model.getEntities(2)))
            warnings.warn(f"{Path(path).name} 不是實體（只有曲面），已自動縫合成實體；"
                          "建議在 CAD 確認後匯出實體", stacklevel=2)
        if len(vols) > 1:
            vols, _ = occ.fragment(vols[:1], vols[1:])
            vols = [v for v in vols if v[0] == 3]
            occ.synchronize()
        if half:
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
            if x0 < -1e-6:
                box = occ.addBox(0, y0 - 1, z0 - 1, x1 + 1, y1 - y0 + 2, z1 - z0 + 2)
                occ.intersect(vols, [(3, box)])
                occ.synchronize()
        gmsh.logger.start()
        try:
            out = _mesh(size, order)
        except Exception as e:                       # gmsh 的錯誤都是 Exception
            raise _report_mesh_failure(path, _with_log(e)) from e
        if len(out[1]) == 0:
            raise _report_mesh_failure(path, _with_log("沒有產生任何四面體"))
        return out
    finally:
        gmsh.finalize()


def headband_solid(R, b, h, size, order=2, half=True, verbose=False):
    """理想化的頭戴實體：半徑 R（中心線）、寬 b（y 方向）、厚 h 的半圓環。

    half=True 只做右半邊（x ≥ 0），在 x = 0 用對稱邊界條件，網格量減半。
    用來和梁模型、解析解比較；實際分析請改用 mesh_step() 讀 CAD。
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", int(verbose))
        gmsh.model.add("headband")
        occ = gmsh.model.occ
        outer = occ.addCylinder(0, -b / 2, 0, 0, b, 0, R + h / 2)
        inner = occ.addCylinder(0, -b / 2, 0, 0, b, 0, R - h / 2)
        ring, _ = occ.cut([(3, outer)], [(3, inner)])
        x0 = 0.0 if half else -(R + h)
        box = occ.addBox(x0, -b, 0, (R + h) - x0, 2 * b, R + h)
        occ.intersect(ring, [(3, box)])
        occ.synchronize()
        return _mesh(size, order)
    finally:
        gmsh.finalize()


def swept_section_solid(section, leg, size, order=2, half=True, verbose=False):
    """用斷面輪廓重建頭戴實體（RD 的 CAD 有破面時使用）。

    幾何：斷面在頭頂（X = 0 平面），繞 Y 軸（前後方向）旋轉 90° 形成四分之一圓弧，
          弧的末端再往下直線延伸 leg（直腳）。half=False 時做左右兩邊。
    section : (n, 2) 斷面多邊形 [(w, r), ...]，w 為寬度（Y），r 為到弧心的半徑
    座標：X 左右、Y 前後、Z 上下；弧心在原點，腳底在 Z = −leg。
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", int(verbose))
        gmsh.model.add("swept")
        occ = gmsh.model.occ
        vols = []
        for sign in ([1] if half else [1, -1]):
            pts = [occ.addPoint(0, w, r) for w, r in section]
            lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
            face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
            out = occ.revolve([(2, face)], 0, 0, 0, 0, sign, 0, np.pi / 2)
            end = [t for t in out if t[0] == 2][0]
            vols.append([t for t in out if t[0] == 3][0])
            if leg > 0:
                out2 = occ.extrude([end], 0, 0, -leg)
                vols.append([t for t in out2 if t[0] == 3][0])
        if len(vols) > 1:
            occ.fuse(vols[:1], vols[1:])
        occ.synchronize()
        return _mesh(size, order)
    finally:
        gmsh.finalize()
