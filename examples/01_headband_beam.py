"""範例 1：頭戴梁模型（從 CAD 中心線 CSV 建模）→ 夾持力與應力。

流程：
    1. 在 CAD 中沿頭戴中心線取點，量每點的寬 b、厚 h，存成 CSV（x, y, z, b, h）
    2. 每兩點之間建立一個 3D 梁元素
    3. 兩端（耳罩）往外撐開 spread_each，模擬戴在頭上
    4. 端點 x 方向反力 = 夾持力

執行：python examples/01_headband_beam.py [CSV 路徑]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

from fem3d.headband import apply_spread, centerline_frame_model, load_centerline_csv  # noqa: E402
from fem3d.post import plot_frame, write_vtu  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

# ---------------- 輸入（單位：mm、N、MPa） ----------------
csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "headband_centerline.csv"
E, nu = 2500.0, 0.38          # 材料（範例：尼龍類塑膠）。鋼片約 E = 200000, nu = 0.3
spread_each = 8.0             # 每一側往外撐開量 = (頭寬 - 自由狀態兩端間距) / 2

# ---------------- 建模 ----------------
points, b, h = load_centerline_csv(csv_path)
model, band = centerline_frame_model(points, b, h, E, nu, ref=(0, 1, 0))
left, right = 0, len(points) - 1
apply_spread(model, left, right, spread_each)

# ---------------- 求解 ----------------
model.solve()

# ---------------- 後處理 ----------------
clamp = model.reaction_sum(right, 0)
U = model.nodal()
top = int(abs(points[:, 0]).argmin())          # 頂點（x 最接近 0 的點）
stress = band.max_normal_stress(model)
e_max = stress.argmax()

print(f"中心線點數：{len(points)}，元素數：{len(band.conn)}")
print(f"每側撐開 {spread_each:.1f} mm（總共 {2 * spread_each:.1f} mm）")
print(f"夾持力（單側）：{clamp:.3f} N")
print(f"頂點位移 (x, y, z)：{U[top, :3].round(4)} mm")
print(f"最大彎曲正應力：{stress.max():.2f} MPa，位置在元素 {e_max}"
      f"（中點座標 {points[band.conn[e_max]].mean(0).round(1)} mm）")
print(f"線性分析下夾持力與撐開量成正比：勁度 = {clamp / spread_each:.4f} N/mm（單側）")

fig = plt.figure(figsize=(11, 4.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
plot_frame(model, band, scale=1.0, ax=ax)
ax.view_init(elev=0, azim=-90)         # 正視圖（從前方看）
ax.set_yticks([])
ax.set_ylabel("")
ax2 = fig.add_subplot(1, 2, 2)
s_mid = points[band.conn].mean(1)
ax2.plot(s_mid[:, 0], stress, "o-", ms=3)
ax2.set_xlabel("x (mm)")
ax2.set_ylabel("max |normal stress| (MPa)")
ax2.set_title(f"clamping force = {clamp:.2f} N per side")
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "01_headband_beam.png", dpi=150)
write_vtu(OUT / "01_headband_beam.vtu", model, band, {"max_stress": stress})
print(f"圖檔：{OUT / '01_headband_beam.png'}")
