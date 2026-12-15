# 3D_FEM
3 Dimension FEM for headband (headphone)

從原本的 2D MATLAB 有限元素程式（`legacy_2d/`）延伸而來的 3D Python 版本，用來分析耳機頭梁的夾持力與應力。

## 兩種模型

| | 梁模型（3D 構架元素） | 實體模型（Tet10） |
|---|---|---|
| 從 CAD 取得 | 中心線點 + 寬、厚 → CSV | STEP → gmsh 自動網格 |
| 速度 | < 1 秒 | 數十秒 |
| 用途 | 設計迭代：夾持力、整體應力 | 最後驗證：局部應力集中 |

理想化半圓頭戴（R = 80、寬 20、厚 3 mm、每側撐開 8 mm）三種方法比較：

| 方法 | 夾持力 (N) | 與解析解差 |
|---|---|---|
| 解析解（Castigliano） | 2.2381 | — |
| 梁模型，80 元素 | 2.2386 | 0.02% |
| Tet10 實體，7.4 萬自由度 | 2.2534 | 0.68% |

大變形（範例 3，塑膠頭戴每側撐開 25 mm）：線性低估夾持力約 22%，Excel 的「100 步更新座標」做法低估約 9.5%（切到 1000 步仍是 9.3%），Newton-Raphson 與步數無關。

## 快速夾持力分析（給 RD）

整條半邊（頭帶鏈 + 耳罩，同 Excel 30 點；建議）：

```bash
# 步驟 1：Creo AutoSection CSV + STEP（選會變形的零件）→ 校正 C → 輸入檔
python -m fem3d.prepare_chain examples/data/hdt863/hdt863_closed.csv \
    --step examples/data/hdt863/HDT863_V0_test2.stp --bodies 0 1 --E 2400 --nu 0.38 \
    --pad-thickness 15 --pad-compression 16 --target-width 150 --out case/
# 步驟 2：夾持力、頭寬、Hc、耳罩角度（轉軸可轉 / 鎖定轉軸）
python -m fem3d.chain case/chain.toml
```

只有頭帶（從 STEP 自動抽中心線）：

```bash
# 步驟 1（每個設計一次）：頭戴 STEP / 網格 / Creo 斷面 → 校正 ㄇ 斷面捲曲常數 C → 輸入檔
python -m fem3d.prepare 頭戴.stp --mesh-size 1.5 --E 1500 --nu 0.4 \
    --hinge 45 95 --rigid-from 82.6 162.4 --target-opening 150 --out case/
# 步驟 2（日常，幾秒）：輸入檔 + 中心線 CSV → 夾持力曲線、變形圖、應力
python -m fem3d.quick case/headband.toml
```

視窗版：雙擊 `start_gui.bat`（或 `build_exe.bat` 打包成 exe 給沒有 Python 的同事），說明見 [GUI_README.txt](GUI_README.txt)。

非平面（ㄇ）頭戴與 LS-DYNA 比較：梁理論誤差 +75%～+200%，校正後 −8%～+7%（Frame 不計入）。

說明見 [docs/快速夾持力流程.md](docs/快速夾持力流程.md)。

## 快速開始

```bash
pip install -r requirements.txt
pytest                                         # 驗證測試
python examples/01_headband_beam.py            # 梁模型（讀 examples/data/headband_centerline.csv）
python examples/02_headband_solid_vs_beam.py   # 解析解 vs 梁 vs Tet10 實體
python examples/03_headband_large_deformation.py   # 大變形：線性 vs Excel 做法 vs Newton
python examples/04_compare_with_excel.py 檔案.xlsm  # 讀夾持力 Excel 模型並比較
python examples/05_headband_frame_sliding.py  # 頭帶 + 蛇籠（frame）滑塊滑動
python examples/06_u_section_calibration.py   # ㄇ 斷面：3D 實體校正梁的等效 EI
```

輸出在 `examples/output/`（`.png` 圖檔、`.vtu` 可用 ParaView 開啟）。

## 文件

- [docs/快速夾持力流程.md](docs/快速夾持力流程.md)：給 RD 的快速流程：模型、輸入格式、LS-DYNA 驗證、限制
- [docs/ㄇ斷面等效校正.md](docs/ㄇ斷面等效校正.md)：ㄇ 斷面翼板捲曲、用 3D 實體校正等效 EI
- [docs/大變形與接觸.md](docs/大變形與接觸.md)：大變形做法、與 Excel 的比較、接觸規劃
- [docs/頭戴建模建議.md](docs/頭戴建模建議.md)：選哪種元素、如何從 CAD 簡化、邊界條件、目前限制
- [docs/程式邏輯說明.md](docs/程式邏輯說明.md)：每個模組在做什麼、和 MATLAB 版的對照、驗證項目
- [docs/3D擴展規劃.md](docs/3D擴展規劃.md)：最初的 2D → 3D 規劃與原始程式問題清單

## 目錄

```
fem3d/
  core.py            Model：自由度編號、EFT、組裝、邊界條件、求解
  elements/
    truss3d.py       3D 桁架
    frame3d.py       3D 構架（梁）← 頭戴梁模型
    solid.py         Tet4 / Tet10 / Hex8 ← 頭戴實體模型
  nonlinear.py       大變形：共旋轉梁 + Newton-Raphson
  sliding.py         頭帶與蛇籠的滑動約束
  contact.py         節點對平面接觸（耳罩與平板，暫停）
  clamp.py           頭帶 + 轉軸 + 耳罩 + 平板（暫停）
  rotations.py       3D 旋轉矩陣工具
  materials.py       3D 彈性矩陣、von Mises
  sections.py        矩形斷面性質
  headband.py        中心線 → 梁模型、耳罩撐開邊界條件、解析解
  gmsh_io.py         STEP → 四面體網格
  quick.py           快速夾持力（步驟 2）：中心線梁 + 剛性臂 + 轉軸
  chain.py           整條半邊（AutoSection 30 點：頭帶鏈 + 耳罩，轉軸可轉 / 鎖定）
  prepare_chain.py   AutoSection CSV + STEP（逐零件 E、剛體區切面）→ 校正 C → chain 輸入檔
  curling.py         ㄇ、工 斷面 φ(κ) = 1/(1 + Cκ²)
  prepare.py         步驟 1：斷面 + 實體校正 C → 輸入檔
  meshfile.py        讀網格（LS-DYNA .k、STEP、meshio）→ Tet10
  mesh_section.py    網格 → 中心線與各站斷面性質
  calibrate.py       實體柔度、C 的校正
  cadframe.py        CAD 座標 ↔ 模型座標（自動判斷上方向、對稱面）
  surface.py         外表面、變形後的實體、STL
clamp_gui.py         視窗介面（start_gui.bat、build_exe.bat、GUI_README.txt）
  mesh.py            長方體網格（驗證用）
  post.py            畫圖、輸出 .vtu
examples/            範例
tests/               驗證測試
legacy_2d/           原始 2D MATLAB 程式（Big5 已轉 UTF-8）
docs/                文件
```

單位：mm、N、MPa。座標：基礎範例為 x 左右、y 前後、z 上下；快速夾持力流程為 X 左右、Y 上、Z 前後。
