"""梁斷面性質。

座標約定（和 frame3d 一致）：
    局部 x 軸：沿梁軸
    局部 y 軸：由使用者給的參考向量決定（頭戴的「寬度」方向）
    局部 z 軸：x × y（頭戴的「厚度」方向）

Iy = ∫ z² dA ：繞局部 y 軸彎曲（在局部 x-z 平面彎）的慣性矩
Iz = ∫ y² dA ：繞局部 z 軸彎曲（在局部 x-y 平面彎）的慣性矩
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Section:
    A: float      # 面積（以下欄位也可以是每個元素一個值的陣列）
    Iy: float     # 繞 y 軸慣性矩
    Iz: float     # 繞 z 軸慣性矩
    J: float      # 扭轉常數（非圓形斷面 ≠ 極慣性矩）
    Wy: float     # 繞 y 軸斷面模數 = Iy / z_max（算彎曲應力用）
    Wz: float     # 繞 z 軸斷面模數 = Iz / y_max


def rectangle(b: float, h: float) -> Section:
    """矩形斷面：b 沿局部 y（寬），h 沿局部 z（厚）。

    扭轉常數 J 使用 Roark 近似式：J = a c³ [1/3 - 0.21 (c/a)(1 - c⁴/(12 a⁴))]，
    a 為長邊、c 為短邊，薄板 (a >> c) 時趨近 a c³ / 3。
    """
    a, c = np.maximum(b, h), np.minimum(b, h)   # 可接受陣列（每個元素一個斷面）
    J = a * c**3 * (1.0 / 3.0 - 0.21 * (c / a) * (1.0 - c**4 / (12.0 * a**4)))
    return Section(A=b * h,
                   Iy=b * h**3 / 12.0,
                   Iz=h * b**3 / 12.0,
                   J=J,
                   Wy=b * h**2 / 6.0,
                   Wz=h * b**2 / 6.0)

