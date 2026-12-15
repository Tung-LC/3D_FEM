"""範例 4：讀取「夾持力有限元」Excel（.xlsm）的模型，比較 Excel 做法與 Newton-Raphson。

Excel 的模型（工作表「首頁」）：
    B52:C81   30 個節點的 (X, Y) 座標（已套用旋角），節點 1 在頭頂、固定
    B4:AD6    29 個元素的 E、I、A（元素 i 連接節點 i → i+1）
    外力      使用者操作介面!C36（N），施加在節點 29 的 X 方向
    結果      D52:E81 為 Excel 算完後的節點座標；開口距離 = 節點 29 X − 節點 1 X（半邊）

本程式把 Excel 的 X-Y 平面放到 3D 的 x-z 平面（Excel 的 Y → z），並把平面外的自由度
（v、θx、θz）全部固定，等同 Excel 的 2D 模型。

執行：python examples/04_compare_with_excel.py 你的檔案.xlsm
（不會把 Excel 的資料存進 repo）
"""
import sys
import warnings

import numpy as np

from fem3d import FrameGroup, Model
from fem3d.nonlinear import solve_nonlinear


def read_excel(path):
    import openpyxl
    warnings.filterwarnings("ignore")
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["首頁"]
    xy0 = np.array([[ws.cell(r, c).value for c in (2, 3)] for r in range(52, 82)], float)
    xy_excel = np.array([[ws.cell(r, c).value for c in (4, 5)] for r in range(52, 82)], float)
    props = np.array([[ws.cell(r, c).value for c in range(2, 31)] for r in (4, 5, 6)], float)
    force = float(wb["使用者操作介面"]["C36"].value)
    return xy0, xy_excel, props, force


def build(xy, props):
    E, I, A = props
    nodes = np.column_stack([xy[:, 0], np.zeros(len(xy)), xy[:, 1]])
    conn = np.column_stack([np.arange(len(xy) - 1), np.arange(1, len(xy))])
    m = Model(nodes, 6)
    # 平面內彎曲用 EIy（ref = y，局部 z 在 x-z 平面內）；平面外的值不影響結果（自由度已固定）
    m.add_group(FrameGroup(conn, EA=E * A, GJ=E * I, EIy=E * I, EIz=E * I, ref=(0, 1, 0)))
    m.fix(0, range(6))                          # 節點 1 全固定（Excel DOFFix = 1, 2, 3）
    m.fix(range(len(xy)), [1, 3, 5], 0.0)       # 平面外自由度固定 → 2D
    return m


TIP = 28            # Excel 節點 29（0 起算 28）


def excel_method(xy0, props, force, n=100):
    """完全照 Excel：外力分 n 份，每份用目前座標重建 K、解一次、更新座標。"""
    xy = xy0.copy()
    for _ in range(n):
        m = build(xy, props)
        m.add_force(TIP, 0, force / n)
        m.solve()
        U = m.nodal()
        xy = xy + U[:, [0, 2]]
    return xy


def main(path):
    xy0, xy_excel, props, force = read_excel(path)
    open_excel = xy_excel[TIP, 0] - xy_excel[0, 0]
    print(f"Excel：外力 {force:.4f} N（{force / 9.81 * 1000:.1f} gf）→ 開口（半邊）{open_excel:.2f} mm")

    # 1. 重現 Excel 做法（確認模型讀取正確）
    xy_rep = excel_method(xy0, props, force)
    diff = np.abs(xy_rep - xy_excel).max()
    print(f"1. 本程式重現 Excel 做法（100 步）：開口 {xy_rep[TIP, 0] - xy_rep[0, 0]:.2f} mm，"
          f"與 Excel 節點座標最大差 {diff:.3g} mm")

    # 2. Newton：同樣的力
    m = build(xy0, props)
    m.add_force(TIP, 0, force)
    solve_nonlinear(m, n_steps=20)
    open_nr = m.nodes[TIP, 0] + m.nodal()[TIP, 0] - m.nodes[0, 0]
    print(f"2. Newton，同樣外力 {force:.4f} N：開口 {open_nr:.2f} mm"
          f"（Excel {open_excel:.2f} mm，差 {open_nr - open_excel:+.2f} mm）")

    # 3. Newton：撐到同樣的開口，需要多少力
    m = build(xy0, props)
    m.fix(TIP, 0, open_excel - (xy0[TIP, 0] - xy0[0, 0]))
    solve_nonlinear(m, n_steps=20)
    F_nr = m.reaction_sum(TIP, 0)
    print(f"3. Newton，撐到同樣開口 {open_excel:.2f} mm：夾持力 {F_nr:.4f} N（{F_nr / 9.81 * 1000:.1f} gf），"
          f"Excel {force / 9.81 * 1000:.1f} gf，差 {F_nr / force - 1:+.1%}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("用法：python examples/04_compare_with_excel.py 檔案.xlsm")
    main(sys.argv[1])
