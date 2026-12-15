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


def _extract(order, owner=None):
    """owner：{gmsh 實體(volume)編號: 原始 body 編號}；給的話另回傳每個元素的 body 編號。"""
    import gmsh

    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = tags.astype(int)
    nodes = coords.reshape(-1, 3)
    index = np.full(tags.max() + 1, -1, dtype=int)
    index[tags] = np.arange(len(tags))

    nen = 4 if order == 1 else 10
    el_tags, node_tags = gmsh.model.mesh.getElementsByType(_TET_TYPE[order])
    conn = index[node_tags.astype(int)].reshape(-1, nen)
    body = None
    if owner is not None:
        body = np.full(len(el_tags), -1, dtype=int)
        pos = {int(t): i for i, t in enumerate(el_tags)}
        for _, vt in gmsh.model.getEntities(3):
            et, _ = gmsh.model.mesh.getElementsByType(_TET_TYPE[order], vt)
            body[[pos[int(t)] for t in et]] = owner.get(vt, -1)

    surfaces = {}
    for dim, tag in gmsh.model.getEntities(2):
        stags, _, _ = gmsh.model.mesh.getNodes(dim, tag, includeBoundary=True)
        surfaces[tag] = np.unique(index[stags.astype(int)])

    # 只保留有被四面體用到的節點（去掉幾何建構時多出的點）
    used = np.unique(conn)
    remap = np.full(len(nodes), -1, dtype=int)
    remap[used] = np.arange(len(used))
    surfaces = {k: remap[v][remap[v] >= 0] for k, v in surfaces.items()}
    if body is not None:
        return nodes[used], remap[conn], surfaces, body
    return nodes[used], remap[conn], surfaces


def _mesh(size, order, owner=None):
    import gmsh

    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.3)
    gmsh.model.mesh.generate(3)
    if order == 2:
        # 邊中點放在直線上（不貼到彎曲的 CAD 曲面），保證薄壁處不會產生 Jacobian ≤ 0 的元素
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.model.mesh.setOrder(2)
    return _extract(order, owner)


class CadError(ValueError):
    """STEP 幾何有問題（破面、無法劃網格）。訊息內含問題位置（CAD 原始座標，mm）。

    boxes：問題位置的範圍 [(xmin, ymin, zmin, xmax, ymax, zmax), ...]（介面標在圖上用）
    """

    def __init__(self, msg, boxes=()):
        super().__init__(msg)
        self.boxes = list(boxes)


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
    return CadError("\n".join(lines), [g[0] for g in groups])


def _report_mesh_failure(path, err, shift=0.0):
    """劃網格失敗：從 gmsh 訊息抓出面的編號、座標，轉成位置。shift：模型已平移 −shift（加回）。"""
    import gmsh

    sh = lambda b: (b[0] + shift, b[1], b[2], b[3] + shift, b[4], b[5])  # noqa: E731

    msg = str(err)
    lines = [f"{Path(path).name}：劃網格失敗（常見原因：破面、面重疊、極小的面或縫）。",
             "gmsh 訊息：" + "\n    ".join(msg.strip().splitlines()[:12])]
    surfs = sorted({int(t) for t in re.findall(r"[Ss]urface\s+(\d+)", msg)})
    valid = {t for _, t in gmsh.model.getEntities(2)}
    boxes = []
    for t in [t for t in surfs if t in valid][:10]:
        boxes.append(sh(gmsh.model.getBoundingBox(2, t)))
        lines.append(f"  面 {t}：{_fmt_box(boxes[-1])}")
    num = r"(-?[\d.]+(?:e[-+]?\d+)?)"
    for x, y, z in re.findall(rf"\(\s*{num}\s*,\s*{num}\s*,\s*{num}\s*\)", msg)[:10]:
        x, y, z = float(x) + shift, float(y), float(z)
        boxes.append((x, y, z, x, y, z))
        lines.append(f"  位置：({x:.2f}, {y:.2f}, {z:.2f})")
    primary = list(boxes)
    for box, L, n in _open_edges()[:5]:
        box = sh(box)
        boxes.append(box)
        lines.append(f"  自由邊（破洞/縫）長 {L:.2f} mm：{_fmt_box(box)}")
    lines.append("座標為 STEP 原始座標（mm）。也可以試著把網格尺寸調小。")
    err = CadError("\n".join(lines), boxes)
    err.primary = primary                          # gmsh 直接指出的位置（不含自由邊）
    return err


def _mesh_holes(vol, shift=0.0):
    """實體 vol 的表面網格中只接一個三角形的邊（網格上的破洞，常是極小的面/縫）→ 分組位置。"""
    import gmsh

    cnt = {}
    for _, s in gmsh.model.getBoundary([(3, vol)], oriented=False):
        types, _, ntags = gmsh.model.mesh.getElements(2, abs(s))
        tri = np.zeros((0, 3), int)
        for ty, nt in zip(types, ntags):            # 2 = 三角形，9 = 二次三角形（前 3 個是角點）
            if ty in (2, 9):
                tri = np.vstack([tri, nt.astype(int).reshape(-1, 3 if ty == 2 else 6)[:, :3]])
        for a, b in ((0, 1), (1, 2), (2, 0)):
            for e in map(tuple, np.sort(tri[:, [a, b]], axis=1)):
                cnt[e] = cnt.get(e, 0) + 1
    bad = [e for e, c in cnt.items() if c != 2]
    if not bad:
        return []
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    P = dict(zip(tags.astype(int), xyz.reshape(-1, 3)))
    pts = np.array([(P[a] + P[b]) / 2 for a, b in bad]) + [shift, 0, 0]
    groups = []                                   # 5 mm 內的邊歸成同一處
    for q in pts:
        for g in groups:
            if np.min(np.linalg.norm(np.array(g) - q, axis=1)) < 5.0:
                g.append(q)
                break
        else:
            groups.append([q])
    return [tuple(np.r_[np.min(g, 0), np.max(g, 0)]) for g in groups]


def _check_volumes(path, order, x0, owner, names):
    """某個實體劃不出四面體時（gmsh 只給警告）→ CadError 指出零件與網格破洞位置。"""
    import gmsh

    empty = [t for _, t in gmsh.model.getEntities(3)
             if len(gmsh.model.mesh.getElementsByType(_TET_TYPE[order], t)[0]) == 0]
    if not empty:
        return
    lines, boxes = [f"{Path(path).name}：有實體劃不出四面體（表面網格沒有封閉，常見原因："
                    "極小的面、很窄的縫、面重疊）。"], []
    for t in empty:
        b = owner.get(t) if owner else None
        name = names[b] if b is not None and b < len(names) else f"實體 {t}"
        holes = _mesh_holes(t, x0)
        lines.append(f"  {name}：" + (f"{len(holes)} 處" if holes else "找不到破洞位置"))
        for h in holes[:10]:
            boxes.append(h)
            lines.append(f"    {_fmt_box(h)}")
    lines.append("座標為 STEP 原始座標（mm）。請在 CAD 修補（或刪掉小特徵）後重新匯出；"
                 "也可以試著改網格尺寸。")
    raise CadError("\n".join(lines), boxes)


def _with_log(err):
    """gmsh 的例外訊息通常很短，細節（面編號、座標）在 log 裡：一起附上。"""
    import gmsh

    log = [m for m in gmsh.logger.get() if m.startswith(("Error", "Warning"))]
    return str(err) + ("\n" + "\n".join(log[-20:]) if log else "")


def _bodies_info():
    """目前模型的實體清單（匯入順序）：name、bbox、volume。"""
    import gmsh

    out = []
    for _, t in gmsh.model.getEntities(3):
        name = gmsh.model.getEntityName(3, t).split("/")[-1] or f"body{len(out) + 1}"
        out.append(dict(name=name, bbox=gmsh.model.getBoundingBox(3, t),
                        volume=gmsh.model.occ.getMass(3, t)))
    names = [b["name"] for b in out]
    for i, b in enumerate(out):                      # 同名（或沒有名稱）時加上編號
        if names.count(b["name"]) > 1:
            b["name"] = f"{b['name']} #{i + 1}"
    return out


def step_bodies(path):
    """STEP 檔裡的實體（零件）清單：[{name, bbox, volume}]，順序 = mesh_step 的 bodies 編號。"""
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
        gmsh.model.add("bodies")
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        return _bodies_info()
    finally:
        gmsh.finalize()


def mesh_step(path, size, order=2, verbose=False, half=False, x0=0.0, bodies=None, cut=None):
    """讀取 STEP 檔並產生四面體網格。

    size  : 目標網格尺寸（和 CAD 同單位，建議 ≤ 厚度的一半）
    order : 1 = Tet4，2 = Tet10（建議）
    half  : True 時只保留 x ≥ 0 的部分（用一個大盒子做布林交集），對稱面在 x = 0
    x0    : CAD 中對稱面的 x；先把模型平移 −x0，讓對稱面在 x = 0（回傳的座標已平移）

    幾何有問題時丟出 CadError，訊息列出問題位置：
        沒有實體 → 自由邊（只接一個面的邊 = 破洞、縫）分組後的位置與長度
        劃網格失敗 → gmsh 指出的面、座標
    多個實體（例如分開畫的肋）會先做 fragment，讓接觸面的網格相連。
    bodies：只用這幾個實體（匯入順序的編號，0 起算；見 step_bodies）。給的話回傳
            (nodes, conn, surfaces, body)，body[e] = 元素 e 屬於哪個實體（原始編號）。
    cut   ：(點, 法向, 半寬) 平移後的座標；切掉點之後（沿法向）、半寬範圍內的部分。
            用在剛體區：剛體區的幾何不影響結果，切掉後那裡的破面也不會讓網格失敗。
    """
    import gmsh

    gmsh.initialize(interruptible=False)   # 可在背景執行緒呼叫（介面）
    try:
        gmsh.option.setNumber("General.Terminal", int(verbose))
        gmsh.model.add("cad")
        occ = gmsh.model.occ
        ents = occ.importShapes(str(path))
        occ.synchronize()
        vols = [v for v in ents if v[0] == 3] or gmsh.model.getEntities(3)
        names = [b["name"] for b in _bodies_info()]
        owner = None
        if bodies is not None:
            if not vols:
                raise CadError(f"{Path(path).name} 沒有實體，不能選零件")
            keep = sorted({int(b) for b in bodies})
            if not keep or keep[0] < 0 or keep[-1] >= len(vols):
                raise ValueError(f"bodies {bodies} 超出範圍（共 {len(vols)} 個實體）")
            drop = [v for i, v in enumerate(vols) if i not in keep]
            if drop:
                occ.remove(drop, recursive=True)
            owner = {vols[i][1]: i for i in keep}
            vols = [vols[i] for i in keep]
            occ.synchronize()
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
            src = vols
            vols, vmap = occ.fragment(vols[:1], vols[1:])
            vols = [v for v in vols if v[0] == 3]
            occ.synchronize()
            owner = _remap_owner(owner, src, vmap)
        if x0:
            occ.translate(vols, -x0, 0, 0)
            occ.synchronize()
        if cut is not None:
            src = vols
            vols, vmap = occ.cut(vols, [_halfspace_box(*cut)])
            vols = [v for v in vols if v[0] == 3]
            occ.synchronize()
            owner = _remap_owner(owner, src, vmap)
        if half:
            xa, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
            if xa < -1e-6:
                box = occ.addBox(0, y0 - 1, z0 - 1, x1 + 1, y1 - y0 + 2, z1 - z0 + 2)
                src = vols
                vols, vmap = occ.intersect(vols, [(3, box)])
                occ.synchronize()
                owner = _remap_owner(owner, src, vmap)
        gmsh.logger.start()
        try:
            out = _mesh(size, order, owner)
        except Exception as e:                       # gmsh 的錯誤都是 Exception
            raise _report_mesh_failure(path, _with_log(e), x0) from e
        _check_volumes(path, order, x0, owner, names)
        if len(out[1]) == 0:
            raise _report_mesh_failure(path, _with_log("沒有產生任何四面體"), x0)
        return out
    finally:
        gmsh.finalize()


def _halfspace_box(point, normal, half_width, depth=500.0):
    """點之後（沿 normal）的大盒子：寬 2×half_width（垂直法向的兩個方向）、深 depth。"""
    import gmsh

    occ = gmsh.model.occ
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    w = float(half_width)
    box = occ.addBox(-w, -w, 0.0, 2 * w, 2 * w, depth)     # 局部 z = 法向
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, n)
    ang = np.arccos(np.clip(z @ n, -1, 1))
    if np.linalg.norm(axis) < 1e-12:
        axis, ang = np.array([1.0, 0.0, 0.0]), (0.0 if n[2] > 0 else np.pi)
    if ang:
        occ.rotate([(3, box)], 0, 0, 0, *axis, ang)
    occ.translate([(3, box)], *np.asarray(point, float))
    return (3, box)


def _remap_owner(owner, src, vmap):
    """布林運算後：新實體編號 → 原始 body（重疊的部分歸第一個 body）。"""
    if owner is None:
        return None
    new = {}
    for (d, t), kids in zip(src, vmap):
        for kd, kt in kids:
            if kd == 3 and kt not in new and t in owner:
                new[kt] = owner[t]
    return new


def step_surface(path, bodies, x0=0.0, n_size=60, max_skip=30):
    """只要外觀的零件（耳殼、耳墊…）：粗的表面三角網格 (xyz, tri)，座標已平移 −x0。

    不做實體網格（這些零件是剛體），所以有小破面也沒關係；劃不出的面略過。
    """
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("surf")
        occ = gmsh.model.occ
        ents = occ.importShapes(str(path))
        occ.synchronize()
        vols = [v for v in ents if v[0] == 3] or gmsh.model.getEntities(3)
        keep = {int(b) for b in bodies}
        drop = [v for i, v in enumerate(vols) if i not in keep]
        if drop:
            occ.remove(drop, recursive=True)
        if x0:
            occ.translate([v for i, v in enumerate(vols) if i in keep], -x0, 0, 0)
        occ.synchronize()
        b = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm(np.subtract(b[3:], b[:3])))
        gmsh.option.setNumber("Mesh.MeshSizeMax", diag / n_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", diag / n_size / 4)
        gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
        for _ in range(max_skip):                    # 劃不出的面隱藏起來再試（外觀用，少幾個面沒關係）
            try:
                gmsh.model.mesh.generate(2)
                break
            except Exception as e:                   # noqa: BLE001
                bad = [int(t) for t in re.findall(r"[Ss]urface\s+(\d+)", str(e))]
                if not bad:
                    break
                gmsh.model.mesh.clear()
                gmsh.model.setVisibility([(2, t) for t in bad], 0)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        if len(tags) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        index = np.full(int(tags.max()) + 1, -1)
        index[tags.astype(int)] = np.arange(len(tags))
        _, nt = gmsh.model.mesh.getElementsByType(2)
        tri = index[nt.astype(int)].reshape(-1, 3)
        return coords.reshape(-1, 3), tri
    finally:
        gmsh.finalize()


def step_preview(path, n_size=80):
    """快速預覽：只劃粗的表面網格（不需要是實體），回傳 dict。

    points : (n, 3) 表面網格節點（CAD 座標）
    bbox   : (xmin, ymin, zmin, xmax, ymax, zmax)
    n_vol  : 實體數；0 表示只有曲面
    error  : 幾何有問題時的 CadError（沒有則 None）；縫得起來的曲面不算錯誤，但 sewn = True
    bodies : 實體清單 [{name, bbox, volume}]（匯入順序；mesh_step 的 bodies 用這個編號）
    """
    import gmsh

    gmsh.initialize(interruptible=False)   # 可在背景執行緒呼叫（介面）
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("preview")
        occ = gmsh.model.occ
        occ.importShapes(str(path))
        occ.synchronize()
        n_vol = len(gmsh.model.getEntities(3))
        bodies = _bodies_info()
        error, sewn = None, False
        if n_vol == 0:
            gmsh.model.remove()
            gmsh.model.add("preview")
            gmsh.option.setNumber("Geometry.OCCSewFaces", 1)
            gmsh.option.setNumber("Geometry.OCCMakeSolids", 1)
            occ.importShapes(str(path))
            occ.synchronize()
            sewn = len(gmsh.model.getEntities(3)) > 0
            if not sewn:
                error = _report_open(path, len(gmsh.model.getEntities(2)))
        bbox = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm(np.subtract(bbox[3:], bbox[:3])))
        gmsh.option.setNumber("Mesh.MeshSizeMax", diag / n_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", diag / n_size / 4)
        try:
            gmsh.model.mesh.generate(2)
            _, coords, _ = gmsh.model.mesh.getNodes()
            pts = coords.reshape(-1, 3)
        except Exception:                            # 表面網格失敗：只用幾何點
            pts = np.array([gmsh.model.getValue(0, t, []) for _, t in gmsh.model.getEntities(0)])
        return dict(points=pts, bbox=bbox, n_vol=n_vol, sewn=sewn, error=error, bodies=bodies)
    finally:
        gmsh.finalize()


def headband_solid(R, b, h, size, order=2, half=True, verbose=False):
    """理想化的頭戴實體：半徑 R（中心線）、寬 b（y 方向）、厚 h 的半圓環。

    half=True 只做右半邊（x ≥ 0），在 x = 0 用對稱邊界條件，網格量減半。
    用來和梁模型、解析解比較；實際分析請改用 mesh_step() 讀 CAD。
    """
    import gmsh

    gmsh.initialize(interruptible=False)   # 可在背景執行緒呼叫（介面）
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

    gmsh.initialize(interruptible=False)   # 可在背景執行緒呼叫（介面）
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
