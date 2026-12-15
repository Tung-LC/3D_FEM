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
=============================================================================
"""
import numpy as np


class PlaneContact:
    def __init__(self, nodes, p_start, p_end, normal, k_pen=1000.0, name=""):
        self.nodes = np.asarray(nodes, dtype=int)
        self.p_start = np.asarray(p_start, float)
        self.p_end = np.asarray(p_end, float)
        n = np.asarray(normal, float)
        self.n = n / np.linalg.norm(n)
        self.k_pen = float(k_pen)
        self.name = name

    def plane_point(self, lam):
        return self.p_start + lam * (self.p_end - self.p_start)

    def gaps(self, x, lam):
        return (x[self.nodes] - self.plane_point(lam)) @ self.n

    def forces(self, x, lam):
        """每個接觸節點受到的接觸力 (節點數, 3)（作用在結構上）。"""
        g = self.gaps(x, lam)
        return (self.k_pen * np.maximum(-g, 0.0))[:, None] * self.n

    def force_tangent(self, x, lam, model):
        """回傳 (f (n_dof,), (rows, cols, vals))：要加進內力與切線勁度的部分。"""
        g = self.gaps(x, lam)
        f = np.zeros(model.n_dof)
        rows, cols, vals = [], [], []
        Kn = self.k_pen * np.outer(self.n, self.n)
        for a, ga in zip(self.nodes, g):
            if ga < 0:
                idx = model.dof(int(a), 0) + np.arange(3)
                f[idx] += self.k_pen * ga * self.n
                rows.append(np.repeat(idx, 3))
                cols.append(np.tile(idx, 3))
                vals.append(Kn.ravel())
        if rows:
            return f, (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals))
        empty = np.zeros(0)
        return f, (empty.astype(int), empty.astype(int), empty)

    def total_force(self, x, lam):
        return self.forces(x, lam).sum(axis=0)
