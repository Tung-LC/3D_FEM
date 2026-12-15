"""範例 6：ㄇ 字型頭戴 —— 用 3D 實體校正梁模型的等效彎曲勁度（方案 B）。

流程：
    1. 參數化 ㄇ 斷面（翼板朝內），算斷面性質（A、形心半徑、I）
    2. 線性 Tet10 實體 vs 線性梁，同樣每側撐開 1 mm →
         固定折減 φ = F_solid / F_beam，以及 φ(κ) = 1/(1 + Cκ²) 的常數 C（fem3d.curling）
    3. 大變形梁分析（Newton-Raphson），比較三種：EI（梁理論）、固定 φ、φ(κ)
       φ(κ)：頭戴撐開變直 → 曲率變小 → 斷面捲曲減少 → 變硬（LS-DYNA 驗證見 docs/快速夾持力流程.md）
    4. 輸出實體變形 .vtu（ParaView：Warp By Vector 放大，可看到腹板橫向捲曲）

尺寸是「相似幾何」的示範值，不是任何實際產品。
執行：python examples/06_u_section_calibration.py [--check-rect]
    --check-rect：另外跑「等 I 實心矩形」驗證（應得 φ ≈ 1，確認流程本身沒有偏差；較慢）
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from fem3d.cad_section import polygon_properties, u_section  # noqa: E402
from fem3d.calibrate import bending_factor, curl_C_from_solid, half_band_line, solid_spread  # noqa: E402
from fem3d.quick import QuickClamp  # noqa: E402
from fem3d.post import write_vtu  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

E, nu = 2500.0, 0.38          # MPa（塑膠示範值）
LEG = 25.0                    # 直腳長度 mm
SIZE = 2.5                    # 實體網格尺寸 mm（2.5、1.5、1.0 的 φ 都是 0.720）
SPREAD_NL = 20.0              # 大變形分析：每側撐開 mm

# ---- 1. 斷面 -------------------------------------------------------------------------
sec = u_section(web_width=34.0, web_t=1.5, flange_h=7.5, flange_t=1.8, r_outer=84.5)
p = polygon_properties(sec)
print(f"斷面：A = {p['A']:.2f} mm²，形心半徑 = {p['cr']:.2f} mm，"
      f"I_撐開 = {p['I_bend']:.1f} mm⁴，I_側向 = {p['I_lat']:.0f} mm⁴")

# ---- 2. 校正 -------------------------------------------------------------------------
phi, Fs, Fb = bending_factor(sec, LEG, E, nu, size=SIZE, verbose=True)
print(f"線性撐開 1 mm/側：梁 {Fb:.4f} N，實體 {Fs:.4f} N → φ = {phi:.3f}")

if "--check-rect" in sys.argv:
    h = (12.0 * p["I_bend"] / 20.0) ** (1.0 / 3.0)            # 寬 20、與 ㄇ 同 I 的矩形
    r0 = p["cr"] + h / 2
    rect = np.array([[-10, r0], [10, r0], [10, r0 - h], [-10, r0 - h]])
    phi_r, _, _ = bending_factor(rect, LEG, E, nu, size=1.2, verbose=True)
    print(f"驗證：等 I 實心矩形 φ = {phi_r:.3f}（應 ≈ 1）")

_, ms, gs = solid_spread(sec, LEG, E, nu, SIZE, spread=1.0)
write_vtu(OUT / "06_u_section_solid.vtu", ms, gs)

# ---- 3. 大變形梁（半模型，轉軸在腳底：fem3d.quick） --------------------------------------
C, _, _ = curl_C_from_solid(sec, LEG, E, nu, size=SIZE)
print(f"φ(κ) = 1/(1 + Cκ²)：C = {C:.0f} mm²（頭頂曲率處 φ = {1 / (1 + C / p['cr']**2):.3f}）")
curves = {}
for name, kw in [("beam theory (section rigid)", {}), (f"constant phi = {phi:.3f}", dict(EI_factor=phi)),
                 (f"phi(kappa), C = {C:.0f}", dict(curl_C=C))]:
    bl = half_band_line(sec, LEG, E, nu, **kw)
    res = QuickClamp(bl, bl.points[-1, :2]).run(SPREAD_NL, n_steps=10)
    curves[name] = (2 * res.spread, res.force)
    print(f"{name}: 每側撐開 {SPREAD_NL} mm → 夾持力 {res.force[-1]:.3f} N")

fig, ax = plt.subplots(figsize=(6, 4))
for name, (o, F) in curves.items():
    ax.plot(o, F, marker="o", ms=3, label=name)
ax.set_xlabel("total opening increase [mm]")
ax.set_ylabel("clamping force [N]")
ax.set_title("U-section headband (linear Tet10 calibration)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "06_u_section_calibration.png", dpi=150)
print("輸出：examples/output/06_u_section_calibration.png、06_u_section_solid.vtu")
