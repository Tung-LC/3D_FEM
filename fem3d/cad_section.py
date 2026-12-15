"""斷面工具：多邊形斷面性質、參數化 ㄇ 斷面、從 CAD（STEP）表面量斷面。

RD 給的 CAD 常有破面，無法直接切實體網格。建議流程：
    1. 從 CAD 表面「量」關鍵資料：在徑向平面切一刀取得斷面輪廓、擬合弧的半徑
       （只需要表面三角網格，有破面也沒關係，只要切到的位置是封閉的）
    2. 用這些資料重建乾淨的幾何（gmsh_io.swept_section_solid）
"""
import numpy as np


# ----------------------------------------------------------------------
# 多邊形斷面性質
# ----------------------------------------------------------------------
def polygon_properties(P):
    """封閉多邊形 P (n, 2) = [(w, r), ...]（w：寬度方向，r：半徑／厚度方向）。

    回傳 dict：A 面積、cw, cr 形心、I_bend = ∫(r − cr)² dA（頭戴撐開時的彎曲）、
              I_lat = ∫(w − cw)² dA（側向彎曲）。
    使用多邊形的 Green 定理公式，頂點順序（順／逆時針）不影響結果。
    """
    P = np.asarray(P, float)
    u, v = P[:, 0], P[:, 1]
    u1, v1 = np.roll(u, -1), np.roll(v, -1)
    c = u * v1 - u1 * v
    A = c.sum() / 2
    cu = ((u + u1) * c).sum() / (6 * A)
    cv = ((v + v1) * c).sum() / (6 * A)
    Ivv = ((v**2 + v * v1 + v1**2) * c).sum() / 12      # ∫ v² dA
    Iuu = ((u**2 + u * u1 + u1**2) * c).sum() / 12      # ∫ u² dA
    A = abs(A)
    return dict(A=A, cw=cu, cr=cv,
                I_bend=abs(Ivv) - A * cv**2,
                I_lat=abs(Iuu) - A * cu**2)


def u_section(web_width, web_t, flange_h, flange_t, r_outer, inward=True):
    """參數化 ㄇ 斷面（頭戴用），回傳多邊形 (w, r)。

    web_width ：腹板總寬（含翼板）
    web_t     ：腹板厚
    flange_h  ：翼板高（含腹板厚）
    flange_t  ：翼板厚
    r_outer   ：腹板外表面的半徑
    inward    ：翼板朝內（朝頭，r 減小方向）
    """
    W, s = web_width / 2, (-1 if inward else 1)
    r0 = r_outer
    r1 = r0 + s * web_t            # 腹板內表面
    r2 = r0 + s * flange_h         # 翼板末端
    pts = [(-W, r0), (W, r0), (W, r2), (W - flange_t, r2), (W - flange_t, r1),
           (-W + flange_t, r1), (-W + flange_t, r2), (-W, r2)]
    return np.array(pts, float)


# ----------------------------------------------------------------------
# 從 CAD 表面量斷面
# ----------------------------------------------------------------------
def tessellate_step(path, size=3.0):
    """STEP → 表面三角網格 (xyz (n,3), tri (m,3))。有破面也可以。需要 gmsh。"""
    import gmsh

    gmsh.initialize(interruptible=False)   # 可在背景執行緒呼叫（介面）
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        index = {t: i for i, t in enumerate(tags)}
        _, nt = gmsh.model.mesh.getElementsByType(2)
        tri = np.array([index[t] for t in nt]).reshape(-1, 3)
        return xyz.reshape(-1, 3), tri
    finally:
        gmsh.finalize()


def slice_loops(xyz, tri, p0, normal, tol=1e-6):
    """用平面（點 p0、法向量 normal）切三角網格，回傳封閉／開放的折線串列（3D 座標）。"""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    d = (xyz - np.asarray(p0, float)) @ n
    segs = []
    for t in tri:
        dd, P = d[t], xyz[t]
        pts = [P[i] + dd[i] / (dd[i] - dd[j]) * (P[j] - P[i])
               for i, j in ((0, 1), (1, 2), (2, 0)) if dd[i] * dd[j] < 0]
        if len(pts) == 2:
            segs.append(pts)
    loops = []
    while segs:
        a, b = segs.pop()
        loop = [a, b]
        while True:
            for k, (p, q) in enumerate(segs):
                if np.linalg.norm(p - loop[-1]) < tol:
                    loop.append(q)
                    segs.pop(k)
                    break
                if np.linalg.norm(q - loop[-1]) < tol:
                    loop.append(p)
                    segs.pop(k)
                    break
            else:
                break
        loops.append(np.array(loop))
    return loops


def fit_circle(points2d):
    """最小平方法擬合圓：回傳 (中心 (2,), 半徑)。"""
    p = np.asarray(points2d, float)
    A = np.column_stack([2 * p, np.ones(len(p))])
    sol = np.linalg.lstsq(A, (p**2).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, float(np.sqrt(sol[2] + c @ c))
