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


def mesh_step(path, size, order=2, verbose=False, half=False):
    """讀取 STEP 檔並產生四面體網格。

    size  : 目標網格尺寸（和 CAD 同單位，建議 ≤ 厚度的一半）
    order : 1 = Tet4，2 = Tet10（建議）
    half  : True 時只保留 x ≥ 0 的部分（用一個大盒子做布林交集），對稱面在 x = 0
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", int(verbose))
        gmsh.model.add("cad")
        occ = gmsh.model.occ
        vols = occ.importShapes(str(path))
        vols = [v for v in vols if v[0] == 3]
        if not vols:
            raise ValueError("STEP 檔中沒有實體（只有曲面？）。請先修補成實體，例如用 FreeCAD")
        occ.synchronize()
        if half:
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
            if x0 < -1e-6:
                box = occ.addBox(0, y0 - 1, z0 - 1, x1 + 1, y1 - y0 + 2, z1 - z0 + 2)
                occ.intersect(vols, [(3, box)])
                occ.synchronize()
        return _mesh(size, order)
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
