"""讀取四面體網格（LS-DYNA .k、或 meshio 支援的格式：.msh、.inp、.vtu …）。

回傳一律為 Tet10，節點順序為本程式（gmsh）的順序：
    角點 0–3，中點 4–9 依序在邊 (0,1) (1,2) (0,2) (0,3) (2,3) (1,3)

各軟體的 Tet10 中點順序不同（LS-DYNA、VTK/meshio、gmsh 都不一樣），所以這裡不靠格式規定，
而是用幾何判斷：每條邊找「最靠近兩角點中點」的中點節點。直邊或微彎的網格都適用。
Tet4 網格會自動在邊中點加節點變成 Tet10（Tet4 彎曲時太硬，不適合校正）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh import tet4_to_tet10

_EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]


def read_k(path):
    """讀 LS-DYNA keyword 檔的 *NODE 與 *ELEMENT_SOLID（固定欄寬格式）。

    回傳 (nodes {id: (x, y, z)}, elems [(pid, [node ids])])。
    *ELEMENT_SOLID 支援兩種寫法：一行 eid pid n1…n8；或第一行 eid pid、第二行節點（10 節點格式）。
    """
    nodes, elems = {}, []
    kw = None
    lines = Path(path).read_text(errors="replace").splitlines()
    i, n = 0, len(lines)
    while i < n:
        L = lines[i]
        if L.startswith("*"):
            kw = L.strip().upper()
            i += 1
            continue
        if L.startswith("$") or not L.strip():
            i += 1
            continue
        if kw == "*NODE":
            nodes[int(L[:8])] = (float(L[8:24]), float(L[24:40]), float(L[40:56]))
            i += 1
        elif kw is not None and kw.startswith("*ELEMENT_SOLID"):
            head = [int(L[k:k + 8]) for k in range(0, len(L.rstrip()), 8)]
            if len(head) > 2:                          # 一行格式
                elems.append((head[1], head[2:]))
                i += 1
            else:                                      # 兩行格式
                nxt = lines[i + 1]
                ids = [int(nxt[k:k + 8]) for k in range(0, len(nxt.rstrip()), 8)]
                elems.append((head[1], ids))
                i += 2
        else:
            i += 1
    return nodes, elems


def _to_gmsh_tet10(X, conn):
    """把任意順序的 10 節點四面體重排成 gmsh 順序（用中點位置判斷）。"""
    P = X[conn]                                        # (ne, 10, 3)
    out = conn.copy()
    for k, (a, b) in enumerate(_EDGES):
        mid = 0.5 * (P[:, a] + P[:, b])
        d = np.linalg.norm(P[:, 4:] - mid[:, None, :], axis=2)   # (ne, 6)
        out[:, 4 + k] = conn[np.arange(len(conn)), 4 + d.argmin(1)]
    # 檢查：每個元素的 6 個中點都要用到且不重複
    if np.any(np.sort(out[:, 4:], axis=1) != np.sort(conn[:, 4:], axis=1)):
        raise ValueError("無法判斷 Tet10 中點順序（中點離邊中點太遠？）")
    return out


def _compact(X_all, conn):
    used = np.unique(conn)
    remap = -np.ones(len(X_all), dtype=int)
    remap[used] = np.arange(len(used))
    return X_all[used], remap[conn]


def load_tet_mesh(path, part=None, up="y", size=None, x0=0.0):
    """讀網格 → (X (n,3), conn (ne,10))，只保留四面體。

    path : .k/.key/.dyn（LS-DYNA）、.stp/.step（gmsh 自動劃 Tet10，全模型會切成 x ≥ 0 的半邊）、
           其他 meshio 支援的格式（.msh、.inp、.vtu …）
    part : LS-DYNA 的 part id（整數或清單）；None = 全部
    size : STEP 的網格尺寸（mm，建議 ≤ 最薄處厚度）
    up   : 原始座標中「上」的軸。本程式用 X = 左右、Y = 上、Z = 前後；
           up = "z" 時轉換 (x, y, z) → (x, z, −y)（右手座標不變）
    x0   : 原始座標中對稱面的 x（先平移 −x0，讓對稱面在 x = 0）
    """
    path = Path(path)
    if path.suffix.lower() in (".stp", ".step"):
        from .gmsh_io import mesh_step

        if size is None:
            raise ValueError("STEP 需要指定網格尺寸 size")
        X, conn, _ = mesh_step(path, size, order=2, half=True, x0=x0)
        X, conn = np.asarray(X, float), np.asarray(conn, int)
        if up == "z":
            X = np.column_stack([X[:, 0], X[:, 2], -X[:, 1]])
        return X, conn
    if path.suffix.lower() in (".k", ".key", ".dyn"):
        nodes, elems = read_k(path)
        parts = None if part is None else set(np.atleast_1d(part).tolist())
        ids = np.array(sorted(nodes))
        index = {a: i for i, a in enumerate(ids)}
        X_all = np.array([nodes[a] for a in ids])
        t10, t4 = [], []
        for pid, c in elems:
            if parts is not None and pid not in parts:
                continue
            u = list(dict.fromkeys(c))                 # 去掉退化的重複節點（8 節點寫法的 Tet4）
            if len(c) == 10 and len(set(c)) == 10:
                t10.append([index[a] for a in c])
            elif len(u) == 4:
                t4.append([index[a] for a in u])
        if t10 and t4:
            raise ValueError("同一組 part 中同時有 Tet4 與 Tet10，請分開指定 part")
        if not t10 and not t4:
            raise ValueError("找不到四面體元素（檢查 part id）")
    else:
        import meshio

        m = meshio.read(path)
        X_all = np.asarray(m.points, float)
        t10 = [c for b in m.cells if b.type == "tetra10" for c in b.data]
        t4 = [c for b in m.cells if b.type == "tetra" for c in b.data]
        if not t10 and not t4:
            raise ValueError("找不到四面體元素")
    if t10:
        X, conn = _compact(X_all, np.asarray(t10, int))
        conn = _to_gmsh_tet10(X, conn)
    else:
        X4, c4 = _compact(X_all, np.asarray(t4, int))
        X, conn = tet4_to_tet10(X4, c4)
        X, conn = np.asarray(X, float), np.asarray(conn, int)
    X = X - [x0, 0.0, 0.0]
    if up == "z":
        X = np.column_stack([X[:, 0], X[:, 2], -X[:, 1]])
    elif up != "y":
        raise ValueError('up 只能是 "y" 或 "z"')
    return X, conn
