"""接觸：節點對剛性平面，無摩擦，罰函數法。

=============================================================================
邏輯
=============================================================================
平面由「平面上一點 p0」和「法向量 n」定義，n 指向允許的那一側（頭的內側）。
每個接觸節點的間隙：

    g = (x − p0) · n          g ≥ 0：沒碰到；g < 0：穿入平面

罰函數法：穿入時，平面用一個很硬的彈簧把節點推回去

    接觸力 F_c = k_pen · (−g) · n        （g < 0 時；否則為 0）

k_pen 很大時穿入量 −g = F_c / k_pen 很小，近似「不能穿透」。
（例：k_pen = 1000 N/mm，接觸力 3 N → 穿入 0.003 mm）

放進 Newton-Raphson：把接觸力當成負的內力

    f_int += −F_c = k_pen · g · n              （只有穿入的節點）
    K_t   += k_pen · n nᵀ                      （對該節點的 3 個位移自由度）

每次疊代都依「目前位置」重新判斷哪些節點有接觸，所以耳罩邊緣哪些點碰到平板，
是計算出來的，不用事先指定。

平板移動：p0 隨載重比例 λ 從 p_start 線性移到 p_end（平板從剛好碰到，慢慢撐開到目標寬度）。

平滑化（smooth = ε > 0，耳墊泡棉用）：很多點同時接觸時，「碰到 / 沒碰到」在疊代中來回跳，
Newton 會不收斂。改用二次過渡（δ = −g = 穿入量）：

    φ(δ) = 0                 δ ≤ 0
         = δ² / (2ε)         0 < δ < ε
         = δ − ε/2           δ ≥ ε          接觸力 = k · φ，切線 = k · dφ/dδ（從 0 連續變到 k）

剛碰到時力 = 0、切線連續；壓下去之後的力比原本少 k·ε/2。ε 可以每個節點不同：
耳墊用 ε = min(smooth, 1e-4 N / k)，每個彈簧點的誤差 < 0.0001 N。
=============================================================================
"""
import numpy as np


class PlaneContact:
    def __init__(self, nodes, p_start, p_end, normal, k_pen=1000.0, name="", smooth=0.0):
        """k_pen：純量，或每個節點一個值（例如耳墊泡棉：k = E × 面積 / 厚度）。"""
        self.nodes = np.asarray(nodes, dtype=int)
        self.p_start = np.asarray(p_start, float)
        self.p_end = np.asarray(p_end, float)
        n = np.asarray(normal, float)
        self.n = n / np.linalg.norm(n)
        self.k_pen = np.broadcast_to(np.asarray(k_pen, float), (len(self.nodes),)).copy()
        self.name = name
        self.smooth = np.broadcast_to(np.asarray(smooth, float), (len(self.nodes),)).copy()

    def _pen(self, g):
        """(穿入量函數 φ, dφ/dδ)，δ = −g：φ = max(δ, 0)，或二次過渡的平滑版（ε = smooth）。"""
        d = -np.asarray(g, float)
        eps = self.smooth
        phi = np.maximum(d, 0.0)
        dphi = (d > 0).astype(float)
        m = (eps > 0) & (d > 0) & (d < eps)
        phi[m] = d[m] ** 2 / (2 * eps[m])
        dphi[m] = d[m] / eps[m]
        big = (eps > 0) & (d >= eps)
        phi[big] = d[big] - eps[big] / 2
        return phi, dphi

    def plane_point(self, lam):
        return self.p_start + lam * (self.p_end - self.p_start)

    def gaps(self, x, lam):
        return (x[self.nodes] - self.plane_point(lam)) @ self.n

    def forces(self, x, lam):
        """每個接觸節點受到的接觸力 (節點數, 3)（作用在結構上）。"""
        phi, _ = self._pen(self.gaps(x, lam))
        return (self.k_pen * phi)[:, None] * self.n

    def force_tangent(self, x, lam, model):
        """回傳 (f (n_dof,), (rows, cols, vals))：要加進內力與切線勁度的部分。"""
        phi, dphi = self._pen(self.gaps(x, lam))
        f = np.zeros(model.n_dof)
        rows, cols, vals = [], [], []
        nn = np.outer(self.n, self.n)
        for a, p_, d_, k in zip(self.nodes, phi, dphi, self.k_pen):
            if d_ > 1e-12:
                idx = model.dof(int(a), 0) + np.arange(3)
                f[idx] -= k * p_ * self.n
                rows.append(np.repeat(idx, 3))
                cols.append(np.tile(idx, 3))
                vals.append((k * d_ * nn).ravel())
        if rows:
            return f, (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals))
        empty = np.zeros(0)
        return f, (empty.astype(int), empty.astype(int), empty)

    def total_force(self, x, lam):
        return self.forces(x, lam).sum(axis=0)


class RigidPadContact(PlaneContact):
    """剛體上的一群點（例如耳墊面的彈簧點）對移動平面的接觸；點不是節點，而是剛性連在 node 上。

    點 i 目前位置：x_i = x_node + R_node · d_i        d_i = 點的原始位置 − node 原始位置
    只考慮平面內（XY）：node 的 ux、uy、θz 三個自由度。設 r_i = R·d_i、n = 平面法向、
    c_i = (r_i × n)_z、φ_i = 穿入量（同 PlaneContact，可平滑），φ'_i = dφ/d(−g)：

        平板給剛體的力    F = Σ k_i φ_i n
        對 node 的彎矩    M = Σ k_i φ_i c_i
        內力（= −接觸力） f_int[ux, uy] −= F、f_int[θz] −= M
        切線勁度（一致，含力臂隨轉動改變的幾何項）
            K_uu = Σ k φ' n nᵀ      K_uθ = K_θuᵀ = Σ k φ' c n      K_θθ = Σ (k φ' c² + k φ (r·n))

    好處：不用為每個點建節點和剛性梁（數百根很長的剛性梁會讓矩陣條件數很差、不收斂）。
    """
    uses_rotation = True

    def __init__(self, node, points, node0, p_start, p_end, normal, k_pen, name="", smooth=0.0):
        P = np.asarray(points, float)
        P = np.column_stack([P, np.zeros(len(P))]) if P.shape[1] == 2 else P
        super().__init__(np.arange(len(P)), p_start, p_end, normal, k_pen, name, smooth)
        self.node = int(node)
        n0 = np.asarray(node0, float)
        self.d = P - (np.r_[n0, 0.0] if n0.size == 2 else n0)
        self.d[:, 2] = 0.0                              # 平面內

    def positions(self, x, R):
        return x[self.node] + self.d @ R[self.node].T

    def _state(self, x, lam, R):
        r = self.d @ R[self.node].T
        g = (x[self.node] + r - self.plane_point(lam)) @ self.n
        phi, dphi = self._pen(g)
        c = r[:, 0] * self.n[1] - r[:, 1] * self.n[0]
        return r, phi, dphi, c

    def forces(self, x, lam, R=None):
        _, phi, _, _ = self._state(x, lam, R)
        return (self.k_pen * phi)[:, None] * self.n

    def force_tangent(self, x, lam, model, R=None):
        r, phi, dphi, c = self._state(x, lam, R)
        k = self.k_pen
        n2 = self.n[:2]
        F = (k * phi).sum() * n2
        M = (k * phi * c).sum()
        idx = np.array([model.dof(self.node, 0), model.dof(self.node, 1), model.dof(self.node, 5)])
        f = np.zeros(model.n_dof)
        f[idx] = -np.r_[F, M]
        kp = k * dphi
        K = np.zeros((3, 3))
        K[:2, :2] = kp.sum() * np.outer(n2, n2)
        K[:2, 2] = K[2, :2] = (kp * c).sum() * n2
        K[2, 2] = (kp * c * c).sum() + (k * phi * (r[:, :2] @ n2)).sum()
        return f, (np.repeat(idx, 3), np.tile(idx, 3), K.ravel())
