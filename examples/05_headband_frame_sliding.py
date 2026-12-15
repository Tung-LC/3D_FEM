"""範例 5：頭帶（headband）+ 蛇籠（frame），滑塊滑動 → frame 吃掉多少夾持力？

模型（全部是假設的示範尺寸，請換成實際 CAD 資料）：
    頭帶：鋼片，半橢圓中心線（左右半寬 75、高 95 mm），寬 12、厚 0.8 mm
    frame：塑膠，在頭帶內側 c = 4 mm，寬 15、厚 3 mm，涵蓋頭帶中間 80% 的弧長
    連接：
        frame 兩端 → 用剛性連桿「固定」在頭帶上（假設；實際固定方式請確認）
        中間每隔一個節點 → 滑塊（法向不分開、切向可滑動、轉角不限制）
    兩端各往外撐開 spread_each，邊界條件同範例 1（大變形 Newton-Raphson）

比較三種情況：
    A. 只有頭帶
    B. 頭帶 + frame，滑塊可滑動（實際設計）
    C. 頭帶 + frame，整條黏死（滑塊也不能滑 → 上限）
    D. 頭帶 + frame，frame 只固定一端（右端），左端也改成滑塊

執行：python examples/05_headband_frame_sliding.py [axial_factor]
      axial_factor：frame 等效軸向勁度 / 實心斷面（預設 1.0）
"""
import numpy as np

from fem3d import FrameGroup, Model, rectangle, shear_modulus
from fem3d.headband import apply_spread, arc_centerline
from fem3d.nonlinear import solve_nonlinear
from fem3d.sliding import SlidingPairs

# ---------------- 參數 ----------------
spread_each = 15.0
n = 41                                              # 頭帶節點數
E_band, nu_band, b_band, h_band = 193000.0, 0.3, 12.0, 0.8
E_frame, nu_frame, b_frame, h_frame = 2500.0, 0.38, 15.0, 3.0
c = 4.0                                             # frame 在頭帶內側的距離
cover = 0.8                                         # frame 涵蓋頭帶弧長的比例
k_slide = 1e6                                       # 滑塊罰函數勁度 (N/mm)
# 蛇籠是鏤空的蛇形結構，設計上就是要容易伸長：等效軸向勁度 = axial_factor × E·b·h
# （1.0 = 實心塑膠條；實際值應由單元格的 3D 實體分析求得）
import sys
axial_factor = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

# ---------------- 幾何 ----------------
band_pts = arc_centerline(95.0, n=n, a=75.0)        # 半橢圓（x 半寬 75、高 95）
tang = np.gradient(band_pts, axis=0)
tang /= np.linalg.norm(tang, axis=1)[:, None]
inward = np.cross(tang, [0, 1, 0])                  # 平面內法向
inward *= np.sign(-(inward * band_pts).sum(1))[:, None]   # 確保指向內側（橢圓中心）

skip = int(round((1 - cover) / 2 * (n - 1)))
fidx = np.arange(skip, n - skip)                    # frame 對應的頭帶節點
frame_pts = band_pts[fidx] + c * inward[fidx]


def build(case):
    """case: 'band' / 'sliding' / 'one_end' / 'glued'"""
    nodes = band_pts if case == "band" else np.vstack([band_pts, frame_pts])
    m = Model(nodes, 6)
    sb = rectangle(b_band, h_band)
    conn = np.column_stack([np.arange(n - 1), np.arange(1, n)])
    m.add_group(FrameGroup.from_section(conn, E_band, shear_modulus(E_band, nu_band), sb))
    constraints = []
    if case != "band":
        nf = len(fidx)
        fnodes = n + np.arange(nf)
        sf = rectangle(b_frame, h_frame)
        fconn = np.column_stack([fnodes[:-1], fnodes[1:]])
        fg = FrameGroup.from_section(fconn, E_frame, shear_modulus(E_frame, nu_frame), sf)
        fg.EA *= axial_factor
        m.add_group(fg)
        # 兩端固定：剛性連桿（頭帶節點 ↔ frame 節點）
        ends = [nf - 1] if case == "one_end" else [0, nf - 1]
        tie = [(fidx[i], fnodes[i]) for i in ends]
        if case == "glued":                         # 黏死：每個對應節點都用剛性連桿
            tie = [(fidx[i], fnodes[i]) for i in range(nf)]
        rig = 1e3 * E_band * sb.Iy
        m.add_group(FrameGroup(tie, rig, rig, rig, rig, ref=(1, 0, 0)))
        if case in ("sliding", "one_end"):
            first = 0 if case == "one_end" else 2       # 只固定一端時，另一端也用滑塊
            pairs = [(fidx[i], fnodes[i]) for i in range(first, nf - 2, 2)]
            constraints.append(SlidingPairs.from_headband(m, range(n), pairs, k=k_slide))
    apply_spread(m, 0, n - 1, spread_each)
    return m, constraints


print(f"每側撐開 {spread_each} mm（大變形），frame 等效軸向勁度 = {axial_factor:g} × 實心")
F = {}
for case, label in [("band", "A. 只有頭帶"), ("sliding", "B. 頭帶 + frame（滑塊）"),
                    ("glued", "C. 頭帶 + frame（黏死）"),
                    ("one_end", "D. frame 只固定一端")]:
    m, cons = build(case)
    solve_nonlinear(m, n_steps=10, constraints=cons)
    F[case] = m.reaction_sum(n - 1, 0)
    extra = ""
    if cons:
        x, R = m.nl_state[0], m.nl_state[1]
        g, s = cons[0].gaps(x, R)
        extra = f"，滑動量最大 {np.abs(s).max():.2f} mm，法向間隙最大 {np.abs(g).max():.1e} mm"
    print(f"  {label:<22}夾持力 {F[case]:.4f} N{extra}")

print("frame 使夾持力增加：")
for case, label in [("sliding", "B 兩端固定 + 滑塊"), ("glued", "C 黏死"), ("one_end", "D 一端固定 + 滑塊")]:
    print(f"  {label:<16}{F[case] / F['band'] - 1:+.0%}")
