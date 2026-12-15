"""3D 構架（梁）元素：Euler-Bernoulli，2 節點，每節點 6 自由度。

節點自由度順序：[u, v, w, θx, θy, θz]
元素自由度順序：[節點1 的 6 個, 節點2 的 6 個]  → 12×12

這是你原本 MATLAB `Function_Make_K_by_B(..., 'bar-beam')` 的 3D 版。2D 的 bar-beam
只有「軸向 + 一個平面內彎曲」；3D 拆成四個互相獨立的部分疊加：

    部分          局部自由度        勁度
    軸向          u1, u2            EA/L
    扭轉          θx1, θx2          GJ/L
    x-y 平面彎曲  v, θz（兩端）     EIz，即 2D beam 的 4×4
    x-z 平面彎曲  w, θy（兩端）     EIy，同樣 4×4，但耦合項正負號相反
                                      （因為右手定則下 θy 正向使 w 減少）

局部座標軸：
    ex = 節點1 → 節點2 的單位向量
    ey = 參考向量 ref 扣掉沿 ex 的分量後正規化（頭戴：取「寬度」方向）
    ez = ex × ey                           （頭戴：「厚度」方向）

2D 只用一個角度 θ 就能決定局部座標；3D 只有兩個節點不夠，因為梁可以繞自身軸轉，
所以需要 ref 來決定斷面方位。

座標轉換：λ = [ex; ey; ez]（3×3），T = diag(λ, λ, λ, λ)（12×12），
          k_global = Tᵀ k_local T
"""
import numpy as np


def local_axes(x1, x2, ref):
    d = np.asarray(x2, float) - np.asarray(x1, float)
    L = np.linalg.norm(d)
    if L == 0:
        raise ValueError("梁元素長度為 0")
    ex = d / L
    ref = np.asarray(ref, float)
    v = ref - (ref @ ex) * ex
    nv = np.linalg.norm(v)
    if nv < 1e-8 * np.linalg.norm(ref):
        raise ValueError("參考向量 ref 與梁軸平行，無法決定斷面方位")
    ey = v / nv
    ez = np.cross(ex, ey)
    return L, np.vstack([ex, ey, ez])


def local_stiffness(L, EA, GJ, EIy, EIz):
    k = np.zeros((12, 12))
    # 軸向
    a = EA / L
    k[np.ix_([0, 6], [0, 6])] = [[a, -a], [-a, a]]
    # 扭轉
    t = GJ / L
    k[np.ix_([3, 9], [3, 9])] = [[t, -t], [-t, t]]
    # x-y 平面彎曲：自由度 v1, θz1, v2, θz2
    c = EIz / L**3
    kb = c * np.array([[12, 6 * L, -12, 6 * L],
                       [6 * L, 4 * L**2, -6 * L, 2 * L**2],
                       [-12, -6 * L, 12, -6 * L],
                       [6 * L, 2 * L**2, -6 * L, 4 * L**2]])
    k[np.ix_([1, 5, 7, 11], [1, 5, 7, 11])] = kb
    # x-z 平面彎曲：自由度 w1, θy1, w2, θy2（耦合項變號）
    c = EIy / L**3
    kb = c * np.array([[12, -6 * L, -12, -6 * L],
                       [-6 * L, 4 * L**2, 6 * L, 2 * L**2],
                       [-12, 6 * L, 12, 6 * L],
                       [-6 * L, 2 * L**2, 6 * L, 4 * L**2]])
    k[np.ix_([2, 4, 8, 10], [2, 4, 8, 10])] = kb
    return k


def transformation(lam):
    return np.kron(np.eye(4), lam)


class FrameGroup:
    """一群 3D 梁元素。

    斷面直接以「勁度」輸入：EA, GJ, EIy, EIz（可為純量或每個元素一個值）。
    這樣複合斷面（例如鋼片包塑膠）可以先自行算等效值再輸入。
    若要算應力，另給 A, Wy, Wz（面積與斷面模數）。
    """
    dof_per_node = 6

    def __init__(self, conn, EA, GJ, EIy, EIz, ref=(0.0, 1.0, 0.0),
                 A=None, Wy=None, Wz=None):
        self.conn = np.asarray(conn, dtype=int).reshape(-1, 2)
        ne = len(self.conn)

        def per_elem(v):
            return None if v is None else np.broadcast_to(np.asarray(v, float), (ne,)).copy()

        self.EA, self.GJ, self.EIy, self.EIz = map(per_elem, (EA, GJ, EIy, EIz))
        self.A, self.Wy, self.Wz = map(per_elem, (A, Wy, Wz))
        self.ref = np.broadcast_to(np.asarray(ref, float), (ne, 3)).copy()

    @classmethod
    def from_section(cls, conn, E, G, section, ref=(0.0, 1.0, 0.0)):
        """由材料 (E, G) 與 sections.Section 建立。"""
        s = section
        return cls(conn, E * s.A, G * s.J, E * s.Iy, E * s.Iz, ref,
                   A=s.A, Wy=s.Wy, Wz=s.Wz)

    def _kT(self, e, X):
        L, lam = local_axes(X[0], X[1], self.ref[e])
        k = local_stiffness(L, self.EA[e], self.GJ[e], self.EIy[e], self.EIz[e])
        return k, transformation(lam)

    def stiffness(self, e, X):
        k, T = self._kT(e, X)
        return T.T @ k @ T

    def end_forces(self, model):
        """每個元素兩端的局部內力 (ne, 12)：
        [N1, Vy1, Vz1, Mx1, My1, Mz1, N2, Vy2, Vz2, Mx2, My2, Mz2]
        為「節點作用在元素上」的力（k_local · u_local）。
        """
        out = np.empty((len(self.conn), 12))
        for e, conn in enumerate(self.conn):
            k, T = self._kT(e, model.nodes[conn])
            out[e] = k @ (T @ model.u[model.eft(conn)])
        return out

    def max_normal_stress(self, model):
        """每個元素兩端中最大的 |σ| ≈ |N|/A + |My|/Wy + |Mz|/Wz（保守估計，忽略剪應力）。"""
        if self.A is None or self.Wy is None or self.Wz is None:
            raise ValueError("需要 A、Wy、Wz 才能計算應力（可用 from_section 建立）")
        f = self.end_forces(model)
        s = np.empty(len(self.conn))
        for e in range(len(self.conn)):
            vals = []
            for N, My, Mz in ((f[e, 0], f[e, 4], f[e, 5]), (f[e, 6], f[e, 10], f[e, 11])):
                vals.append(abs(N) / self.A[e] + abs(My) / self.Wy[e] + abs(Mz) / self.Wz[e])
            s[e] = max(vals)
        return s
