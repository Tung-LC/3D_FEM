"""3D 實體等參元素：Tet4、Tet10、Hex8（每節點 3 自由度 u, v, w）。

這是你原本 MATLAB `Function_Make_PlateStress_K.m`（Q4 平面應力）的 3D 版，步驟一模一樣，
只是全部升一維，並且改用「數值」高斯積分（原版用符號運算 syms，3D 會非常慢）：

    對每個高斯點 (ξ, η, ζ)，權重 w：
      1. 形狀函數對自然座標微分 dN/dξ                    (nen × 3)
      2. Jacobian  J = (dN/dξ)ᵀ X                        (3 × 3)，X 為節點座標 (nen × 3)
      3. 對實際座標微分 dN/dx = J⁻¹ (dN/dξ)ᵀ              (3 × nen)
      4. 組 B 矩陣（6 × 3nen），應變 ε = B u_e
      5. ke += Bᵀ D B · det(J) · w

    （2D 版多乘一個厚度 h；3D 沒有厚度，體積已在 det(J) 裡。）

B 矩陣（每個節點佔 3 欄，Nx = ∂Ni/∂x …）：
    [ Nx  0   0  ]  εx
    [ 0   Ny  0  ]  εy
    [ 0   0   Nz ]  εz
    [ Ny  Nx  0  ]  γxy
    [ 0   Nz  Ny ]  γyz
    [ Nz  0   Nx ]  γzx

元素選擇建議（頭戴這種薄而彎曲的零件）：
    Tet10 ：首選。CAD 自動網格都是四面體，二次元素彎曲表現好。
    Tet4  ：常應變元素，彎曲時嚴重偏硬，薄件需要非常細的網格，只建議用於驗證。
    Hex8  ：Q4 的直接延伸，適合規則形狀；彎曲時有剪力鎖死（shear locking），也偏硬。

節點順序和 gmsh 相同：
    Tet4 ：頂點 0(0,0,0) 1(1,0,0) 2(0,1,0) 3(0,0,1)
    Tet10：頂點 0~3，邊中點 4:(0,1) 5:(1,2) 6:(0,2) 7:(0,3) 8:(2,3) 9:(1,3)
    Hex8 ：底面 0~3 逆時針（ζ=-1），頂面 4~7 在其正上方（ζ=+1）
"""
import numpy as np

from ..materials import isotropic_D, von_mises

# ----------------------------------------------------------------------
# 形狀函數：回傳 N (nen,) 與 dN/dξ (nen, 3)
# ----------------------------------------------------------------------


def _tet4(p):
    xi, eta, zeta = p
    N = np.array([1 - xi - eta - zeta, xi, eta, zeta])
    dN = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    return N, dN


_TET10_EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]


def _tet10(p):
    # 體積座標 L0..L3 與其對 (ξ, η, ζ) 的微分
    L, dL = _tet4(p)
    N = np.empty(10)
    dN = np.empty((10, 3))
    for i in range(4):                       # 頂點：Li (2 Li - 1)
        N[i] = L[i] * (2 * L[i] - 1)
        dN[i] = (4 * L[i] - 1) * dL[i]
    for k, (i, j) in enumerate(_TET10_EDGES):  # 邊中點：4 Li Lj
        N[4 + k] = 4 * L[i] * L[j]
        dN[4 + k] = 4 * (L[i] * dL[j] + L[j] * dL[i])
    return N, dN


_HEX8_NAT = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def _hex8(p):
    a = 1 + _HEX8_NAT * np.asarray(p)        # (8, 3)：(1+ξξi), (1+ηηi), (1+ζζi)
    N = a.prod(axis=1) / 8
    dN = np.empty((8, 3))
    dN[:, 0] = _HEX8_NAT[:, 0] * a[:, 1] * a[:, 2] / 8
    dN[:, 1] = _HEX8_NAT[:, 1] * a[:, 0] * a[:, 2] / 8
    dN[:, 2] = _HEX8_NAT[:, 2] * a[:, 0] * a[:, 1] / 8
    return N, dN


# ----------------------------------------------------------------------
# 高斯積分點：(點座標 (ngp,3), 權重 (ngp,))
# ----------------------------------------------------------------------

def _quad_tet1():
    return np.array([[0.25, 0.25, 0.25]]), np.array([1 / 6])


def _quad_tet4():
    a, b = 0.5854101966249685, 0.1381966011250105
    pts = np.array([[b, b, b], [a, b, b], [b, a, b], [b, b, a]])
    return pts, np.full(4, 1 / 24)


def _quad_hex2():
    g = 1 / np.sqrt(3)
    pts = np.array([[i, j, k] for k in (-g, g) for j in (-g, g) for i in (-g, g)])
    return pts, np.ones(8)


ELEMENT_TYPES = {
    #  名稱     節點數 形狀函數  積分規則
    "tet4": (4, _tet4, _quad_tet1),
    "tet10": (10, _tet10, _quad_tet4),
    "hex8": (8, _hex8, _quad_hex2),
}


def B_matrix(dNdx):
    """dNdx: (3, nen) → B: (6, 3 nen)"""
    nen = dNdx.shape[1]
    B = np.zeros((6, 3 * nen))
    Nx, Ny, Nz = dNdx
    B[0, 0::3] = Nx
    B[1, 1::3] = Ny
    B[2, 2::3] = Nz
    B[3, 0::3], B[3, 1::3] = Ny, Nx
    B[4, 1::3], B[4, 2::3] = Nz, Ny
    B[5, 0::3], B[5, 2::3] = Nz, Nx
    return B


class SolidGroup:
    dof_per_node = 3

    def __init__(self, conn, etype, E, nu):
        if etype not in ELEMENT_TYPES:
            raise ValueError(f"未知元素 {etype}，可用：{list(ELEMENT_TYPES)}")
        self.etype = etype
        nen, self._shape, quad = ELEMENT_TYPES[etype]
        self.conn = np.asarray(conn, dtype=int).reshape(-1, nen)
        self.gauss_pts, self.gauss_w = quad()
        self.D = isotropic_D(E, nu)

    def _B_detJ(self, X, p):
        _, dN = self._shape(p)
        J = dN.T @ X
        detJ = np.linalg.det(J)
        if detJ <= 0:
            raise ValueError("Jacobian ≤ 0：元素翻轉或節點順序錯誤")
        dNdx = np.linalg.solve(J, dN.T)
        return B_matrix(dNdx), detJ

    def stiffness(self, e, X):
        n = 3 * len(X)
        ke = np.zeros((n, n))
        for p, w in zip(self.gauss_pts, self.gauss_w):
            B, detJ = self._B_detJ(X, p)
            ke += B.T @ self.D @ B * detJ * w
        return ke

    def gauss_stresses(self, model):
        """每個元素每個高斯點的應力 (ne, ngp, 6)。"""
        out = np.empty((len(self.conn), len(self.gauss_w), 6))
        for e, conn in enumerate(self.conn):
            X = model.nodes[conn]
            ue = model.u[model.eft(conn)]
            for g, p in enumerate(self.gauss_pts):
                B, _ = self._B_detJ(X, p)
                out[e, g] = self.D @ (B @ ue)
        return out

    def element_von_mises(self, model):
        """每個元素高斯點中最大的 von Mises 應力 (ne,)。"""
        return von_mises(self.gauss_stresses(model)).max(axis=1)

    def volume(self, nodes):
        v = 0.0
        for conn in self.conn:
            X = nodes[conn]
            for p, w in zip(self.gauss_pts, self.gauss_w):
                _, dN = self._shape(p)
                v += np.linalg.det(dN.T @ X) * w
        return v
