"""範例 2：同一個理想化半圓頭戴，用「解析解、梁模型、Tet10 實體模型」三種方法比較。

目的：確認梁模型（快）和實體模型（慢、可接 CAD）結果一致，之後可以放心用梁模型做設計迭代，
      只在最後用實體模型看局部應力。

實體模型只做右半邊（x ≥ 0），利用對稱：
    對稱面 x = 0：ux = 0（對稱條件：不能左右動，也排除繞 y、z 軸轉動）
    對稱面上前、後緣各取一點：uz = 0（排除上下平移與繞 x 軸轉動）
    其中一點：uy = 0（排除前後平移）
    → 只拘束剛體運動所需的最少自由度，不額外限制 Poisson 收縮（否則會出現假的應力尖峰）
    耳罩端面 z = 0：ux = spread_each（整面往外推，仍可自由轉動）
    → 端面 x 方向反力總和 = 夾持力

執行：python examples/02_headband_solid_vs_beam.py
"""
import time
from pathlib import Path

import numpy as np

from fem3d import Model, SolidGroup, rectangle
from fem3d.gmsh_io import headband_solid
from fem3d.headband import (apply_spread, arc_centerline, centerline_frame_model,
                            quarter_arc_spread_compliance)
from fem3d.post import write_vtu

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

R, b, h = 80.0, 20.0, 3.0        # 中心線半徑、寬、厚（mm）
E, nu = 2500.0, 0.38
spread_each = 8.0
mesh_size = 1.5                  # 約為厚度的一半 → 厚度方向至少 2 層 Tet10

# ---------------- 1. 解析解 ----------------
EI = E * rectangle(b, h).Iy
P_exact = spread_each / quarter_arc_spread_compliance(R, EI)

# ---------------- 2. 梁模型 ----------------
pts = arc_centerline(R, n=81)
beam, _ = centerline_frame_model(pts, b, h, E, nu)
apply_spread(beam, 0, len(pts) - 1, spread_each)
beam.solve()
P_beam = beam.reaction_sum(len(pts) - 1, 0)

# ---------------- 3. Tet10 實體模型 ----------------
t0 = time.time()
nodes, conn, _ = headband_solid(R, b, h, mesh_size, order=2, half=True)
solid = Model(nodes, 3)
grp = solid.add_group(SolidGroup(conn, "tet10", E, nu))

tol = 1e-6
sym = np.where(np.abs(nodes[:, 0]) < tol)[0]                 # 對稱面 x = 0
end = np.where((np.abs(nodes[:, 2]) < tol) & (nodes[:, 0] > 0))[0]  # 耳罩端面 z = 0
solid.fix(sym, 0, 0.0)
mid_z = sym[np.argsort(np.abs(nodes[sym, 2] - R))]            # 對稱面上靠中心線高度的節點
front = mid_z[nodes[mid_z, 1] > b / 2 - tol][0]               # 前緣 y = +b/2
back = mid_z[nodes[mid_z, 1] < -b / 2 + tol][0]               # 後緣 y = -b/2
solid.fix([front, back], 2, 0.0)
solid.fix(front, 1, 0.0)
solid.fix(end, 0, spread_each)
solid.solve()
P_solid = solid.reaction_sum(end, 0)
vm = grp.element_von_mises(solid)
t_solid = time.time() - t0

print(f"幾何：R = {R} mm、寬 b = {b} mm、厚 h = {h} mm；每側撐開 {spread_each} mm")
print(f"{'方法':<12}{'夾持力 (N)':>12}{'與解析解差':>12}")
print(f"{'解析解':<12}{P_exact:>12.4f}{'—':>12}")
print(f"{'梁 (80 元素)':<12}{P_beam:>12.4f}{P_beam / P_exact - 1:>12.2%}")
print(f"{'Tet10 實體':<12}{P_solid:>12.4f}{P_solid / P_exact - 1:>12.2%}")
print(f"實體網格：{len(nodes)} 節點、{len(conn)} 個 Tet10、{solid.n_dof} 自由度，耗時 {t_solid:.1f} s")
print(f"實體最大 von Mises：{vm.max():.2f} MPa；"
      f"梁理論最大彎曲應力（頂點 M = P R）：{P_exact * R / rectangle(b, h).Wy:.2f} MPa")

write_vtu(OUT / "02_headband_solid.vtu", solid, grp, {"von_mises": vm})
print(f"ParaView 檔：{OUT / '02_headband_solid.vtu'}")
