"""材料：等向性線彈性。"""
import numpy as np


def shear_modulus(E: float, nu: float) -> float:
    return E / (2.0 * (1.0 + nu))


def isotropic_D(E: float, nu: float) -> np.ndarray:
    """3D 等向性彈性矩陣 D (6×6)，σ = D ε。

    應變／應力分量順序：[εx, εy, εz, γxy, γyz, γzx]（γ 為工程剪應變 = 2ε）。
    """
    if not (-1.0 < nu < 0.5):
        raise ValueError("Poisson 比必須介於 -1 與 0.5 之間")
    c = E / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[:3, :3] = nu
    np.fill_diagonal(D[:3, :3], 1 - nu)
    D[3, 3] = D[4, 4] = D[5, 5] = (1 - 2 * nu) / 2
    return c * D


def von_mises(s) -> np.ndarray:
    """由 [σx, σy, σz, τxy, τyz, τzx] 計算 von Mises 等效應力（最後一軸為分量）。"""
    s = np.asarray(s)
    sx, sy, sz, txy, tyz, tzx = (s[..., i] for i in range(6))
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                   + 3.0 * (txy ** 2 + tyz ** 2 + tzx ** 2))
