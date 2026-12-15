"""頭戴（headband）專用的建模工具：從 CAD 簡化到有限元素模型。

座標約定（全部範例都用這個）：
    x：左右（兩個耳罩的連線方向）
    y：前後（頭戴的「寬度」方向）
    z：上下（頭頂方向）
    頭戴中心線落在 x-z 平面上，兩端（耳罩）在 z = 0，頂點在 x = 0。
單位：mm、N、MPa（N/mm²），三者一致即可不用換算。

路線 1：梁模型（快，適合設計迭代）
    CAD 中沿頭戴中心線取點 → CSV [x, y, z, b, h]（每點的寬、厚）
    → centerline_frame_model() → 3D 構架元素

路線 2：實體模型（慢，適合看局部應力集中）
    CAD 匯出 STEP（先刪除倒角、文字、小孔等細節）
    → fem3d.gmsh_io.mesh_step() → Tet10 實體元素
"""
import numpy as np

from .core import Model
from .elements import FrameGroup
from .materials import shear_modulus
from .sections import rectangle


def arc_centerline(R, n=41, a=None):
    """產生理想化中心線：半圓（或半橢圓），兩端在 z=0。

    R : 半圓半徑（= 頂點高度）
    a : 若給定，為半橢圓的左右半寬（x 方向），R 為高度
    回傳 (n, 3) 座標，從左端 (-a, 0, 0) 經頂點 (0, 0, R) 到右端 (a, 0, 0)。
    """
    a = R if a is None else a
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    return np.column_stack([a * np.sin(t), np.zeros(n), R * np.cos(t)])


def load_centerline_csv(path):
    """讀 CSV：欄位 x, y, z, b, h（第一列為標題）。點需沿中心線依序排列。

    回傳 points (n,3), b (n,), h (n,)
    """
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] < 5:
        raise ValueError("CSV 需要 5 欄：x, y, z, b, h")
    return data[:, :3], data[:, 3], data[:, 4]


def centerline_frame_model(points, b, h, E, nu, ref=(0.0, 1.0, 0.0)):
    """由中心線點建立 3D 構架模型。

    points : (n, 3) 中心線點（依序）
    b, h   : 每個點的寬度（沿 ref 方向）與厚度，可為純量或 (n,) 陣列
    ref    : 決定斷面方位的參考向量，頭戴取前後方向 y = (0, 1, 0)

    每兩個相鄰點之間建立一個梁元素，元素斷面取兩端 b、h 的平均。
    回傳 (model, frame_group)
    """
    points = np.asarray(points, float)
    n = len(points)
    b = np.broadcast_to(np.asarray(b, float), (n,))
    h = np.broadcast_to(np.asarray(h, float), (n,))
    conn = np.column_stack([np.arange(n - 1), np.arange(1, n)])
    sec = rectangle(0.5 * (b[:-1] + b[1:]), 0.5 * (h[:-1] + h[1:]))

    model = Model(points, dof_per_node=6)
    group = model.add_group(FrameGroup.from_section(conn, E, shear_modulus(E, nu), sec, ref))
    return model, group


def apply_spread(model, left, right, spread_each, dofs_extra=(1, 2, 3)):
    """耳罩撐開的邊界條件（梁模型）。

    left, right  : 左右端節點編號
    spread_each  : 每一側往外移動的量（總撐開量 = 2 × spread_each）
    dofs_extra   : 兩端另外固定為 0 的自由度。預設 v、w、θx：
                   - v (1)、w (2)：耳罩不上下、不前後移動
                   - θx (3)     ：不讓頭戴繞兩端連線前後擺動（否則為機構、K 奇異）
                   θy、θz 不固定 = 耳罩端可自由轉動（類似鉸接）。
    兩端的 x 方向反力即為夾持力（大小相等、方向相反）。
    """
    model.fix(left, 0, -spread_each)
    model.fix(right, 0, +spread_each)
    for d in dofs_extra:
        model.fix([left, right], d, 0.0)


def quarter_arc_spread_compliance(R, EI):
    """解析解：半圓頭戴、兩端各受水平力 P 撐開時，每一側的位移 δ = P π R³ / (4 E I)。

    推導（Castigliano，只計彎曲能）：取一半（四分之一圓），頂點因對稱視為固定，
    角度 φ 從頂點量起，彎矩 M(φ) = P R cos φ，
    δ = ∫ M (∂M/∂P) / EI ds = ∫₀^{π/2} P R² cos²φ · R dφ / EI = π P R³ / (4 EI)
    回傳柔度 δ/P。
    """
    return np.pi * R**3 / (4.0 * EI)
