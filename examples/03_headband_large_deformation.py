"""範例 3：頭戴大變形 —— 線性 vs Excel 做法 vs Newton-Raphson。

三種算法，同一個頭戴（examples/data/headband_centerline.csv），每側撐開 spread_each：

    A. 線性（小變形）：K 只算一次
    B. Excel 做法：撐開量切成 n 等份，每份用「目前座標」重建線性 K、解一次、更新座標、
       累加反力。沒有平衡疊代 → 誤差會累積。
    C. Newton-Raphson + 共旋轉梁：每一步疊代到內外力平衡（殘差 < 1e-8）

執行：python examples/03_headband_large_deformation.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from fem3d import FrameGroup, Model  # noqa: E402
from fem3d.headband import apply_spread, centerline_frame_model, load_centerline_csv  # noqa: E402
from fem3d.nonlinear import solve_nonlinear  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

E, nu = 2500.0, 0.38
spread_each = 25.0
points, b, h = load_centerline_csv(HERE / "data" / "headband_centerline.csv")
left, right = 0, len(points) - 1


def build(coords):
    model, band = centerline_frame_model(points, b, h, E, nu)
    if coords is not None:            # 用新座標、但斷面沿用原本的（Excel 做法）
        model = Model(coords, 6)
        model.add_group(FrameGroup(band.conn, band.EA, band.GJ, band.EIy, band.EIz, band.ref))
    return model


# ---------------- A. 線性 ----------------
m = build(None)
apply_spread(m, left, right, spread_each)
m.solve()
k_lin = m.reaction_sum(right, 0) / spread_each


# ---------------- B. Excel 做法 ----------------
def excel_method(n):
    coords = points.copy()
    force, hist = 0.0, [(0.0, 0.0)]
    for k in range(n):
        mk = build(coords)
        apply_spread(mk, left, right, spread_each / n)     # 每步只撐開 1/n
        mk.solve()
        coords = coords + mk.nodal()[:, :3]                  # 更新幾何
        force += mk.reaction_sum(right, 0)                   # 累加反力
        hist.append(((k + 1) * spread_each / n, force))
    return np.array(hist)


excel = {n: excel_method(n) for n in (10, 100, 1000)}

# ---------------- C. Newton-Raphson ----------------
m = build(None)
apply_spread(m, left, right, spread_each)
res = solve_nonlinear(m, n_steps=10)
lam, Fn = res.reaction_history(m, right, 0)
newton = np.column_stack([lam * spread_each, Fn])
iters = [s.iterations for s in res.steps]

# Newton 步數敏感度：答案應與步數無關
m5 = build(None)
apply_spread(m5, left, right, spread_each)
solve_nonlinear(m5, n_steps=5)
F5 = m5.reaction_sum(right, 0)

# ---------------- 輸出 ----------------
F_newton = newton[-1, 1]
print(f"每側撐開 {spread_each} mm，夾持力（單側）：")
print(f"  A. 線性                     {k_lin * spread_each:8.4f} N   ({k_lin * spread_each / F_newton - 1:+.2%})")
for n, hst in excel.items():
    print(f"  B. Excel 做法 {n:>4} 步        {hst[-1, 1]:8.4f} N   ({hst[-1, 1] / F_newton - 1:+.2%})")
print(f"  C. Newton-Raphson 10 步     {F_newton:8.4f} N   （每步疊代次數 {iters}）")
print(f"     Newton-Raphson  5 步     {F5:8.4f} N   （差 {abs(F5 / F_newton - 1):.1e}，答案與步數無關）")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
s = np.linspace(0, spread_each, 2)
ax.plot(s, k_lin * s, "k--", lw=1, label="A. linear")
for n, hst in excel.items():
    ax.plot(hst[:, 0], hst[:, 1], lw=1.2, label=f"B. Excel method, {n} steps")
ax.plot(newton[:, 0], newton[:, 1], "o-", color="tab:red", ms=4, label="C. Newton-Raphson")
ax.set_xlabel("spread per side (mm)")
ax.set_ylabel("clamping force per side (N)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "03_large_deformation.png", dpi=150)
print(f"圖檔：{OUT / '03_large_deformation.png'}")
