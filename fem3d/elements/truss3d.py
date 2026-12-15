"""3D 桁架元素（2 節點，每節點 3 自由度 u, v, w）。

和 2D 桁架唯一的差別：角度 θ（c = cosθ, s = sinθ）換成方向餘弦 c = [l, m, n]。

    ke = (E A / L) [  c cᵀ  -c cᵀ ]
                   [ -c cᵀ   c cᵀ ]        (6×6，已在全域座標)
"""
import numpy as np


class TrussGroup:
    dof_per_node = 3

    def __init__(self, conn, E, A):
        self.conn = np.asarray(conn, dtype=int).reshape(-1, 2)
        ne = len(self.conn)
        self.E = np.broadcast_to(np.asarray(E, float), (ne,)).copy()
        self.A = np.broadcast_to(np.asarray(A, float), (ne,)).copy()

    @staticmethod
    def _geom(X):
        d = X[1] - X[0]
        L = np.linalg.norm(d)
        if L == 0:
            raise ValueError("桁架元素長度為 0")
        return L, d / L

    def stiffness(self, e, X):
        L, c = self._geom(X)
        cc = np.outer(c, c)
        return self.E[e] * self.A[e] / L * np.block([[cc, -cc], [-cc, cc]])

    def axial_forces(self, model):
        """軸力 N = EA/L · cᵀ (u_j - u_i)，正值為拉力。"""
        U = model.nodal()
        N = np.empty(len(self.conn))
        for e, (i, j) in enumerate(self.conn):
            L, c = self._geom(model.nodes[[i, j]])
            N[e] = self.E[e] * self.A[e] / L * c @ (U[j] - U[i])
        return N
