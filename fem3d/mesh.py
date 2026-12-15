"""簡單的結構化網格產生器（長方體），用於驗證與小型範例。

實際頭戴幾何請用 gmsh_io（從 CAD 匯入）。
"""
from itertools import permutations

import numpy as np

from .elements.solid import _TET10_EDGES

# Hex8 局部節點 → 自然座標的 (i, j, k) 位元，順序與 gmsh 相同
_HEX_BITS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
             (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def box_hex8(Lx, Ly, Lz, nx, ny, nz, origin=(0.0, 0.0, 0.0)):
    """長方體切成 nx×ny×nz 個 Hex8。回傳 nodes (N,3), conn (ne,8)。"""
    xs = np.linspace(0, Lx, nx + 1) + origin[0]
    ys = np.linspace(0, Ly, ny + 1) + origin[1]
    zs = np.linspace(0, Lz, nz + 1) + origin[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    conn = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                conn.append([nid(i + a, j + b, k + c) for a, b, c in _HEX_BITS])
    return nodes, np.array(conn, dtype=int)


def hex8_to_tet4(nodes, conn):
    """每個 Hex8 切成 6 個 Tet4（Kuhn 分割，相鄰元素面會吻合）。"""
    bit_to_local = {b: i for i, b in enumerate(_HEX_BITS)}
    local_tets = []
    for perm in permutations(range(3)):
        path = [(0, 0, 0)]
        p = [0, 0, 0]
        for ax in perm:
            p[ax] = 1
            path.append(tuple(p))
        local_tets.append([bit_to_local[b] for b in path])
    tets = []
    for hexc in conn:
        for lt in local_tets:
            t = list(hexc[lt])
            X = nodes[t]
            if np.linalg.det((X[1:] - X[0]).T) < 0:   # 保證體積為正
                t[1], t[2] = t[2], t[1]
            tets.append(t)
    return np.array(tets, dtype=int)


def tet4_to_tet10(nodes, conn):
    """在每條邊中點加節點，Tet4 → Tet10（共用邊只產生一個節點）。"""
    nodes = list(map(tuple, nodes))
    edge_node = {}
    out = []
    for t in conn:
        mids = []
        for i, j in _TET10_EDGES:
            key = tuple(sorted((t[i], t[j])))
            if key not in edge_node:
                edge_node[key] = len(nodes)
                nodes.append(tuple((np.array(nodes[t[i]]) + np.array(nodes[t[j]])) / 2))
            mids.append(edge_node[key])
        out.append(list(t) + mids)
    return np.array(nodes), np.array(out, dtype=int)
