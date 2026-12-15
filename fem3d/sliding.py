"""滑動約束：頭帶（headband）與蛇籠（frame）之間的卡榫滑塊。

=============================================================================
邏輯
=============================================================================
每個滑塊用一對（或數對）節點代表：A 在頭帶上、B 在 frame 上。

在節點 A 上定義三個方向，初始值由幾何決定，之後跟著 A 的旋轉矩陣 R_A 一起轉：
    t  ：頭帶切線（沿頭帶方向）               → 允許滑動，不約束
    n1 ：平面內法向（頭帶厚度方向）            → 不能分開也不能壓入
    n2 ：平面外法向（頭帶寬度方向，前後）      → 不能分開（可用 lateral=False 放開）

    t = R_A t0,  n1 = R_A n1_0,  n2 = R_A n2_0
    d = x_B − x_A                             （A 到 B 的向量）
    法向間隙 g_i = d · n_i − d0 · n_i0        （和初始相比的變化，要求 = 0）
    滑動量   s   = d · t   − d0 · t0          （只輸出，不約束）

轉角：A、B 的轉角互不約束（滑塊可以相對轉動）。若一個滑塊用兩對節點（兩端各一對），
兩對一起就會限制相對轉動，和實際卡榫的行為一致。

罰函數法（和平板接觸同一個想法）：
    能量 W = ½ k Σ g_i²
    內力 f = k Σ g_i ∇g_i
    勁度 K ≈ k Σ ∇g_i ∇g_iᵀ          （對稱）

    ∇g_i 對各自由度：
        x_A :  −n_i
        θ_A :  n_i × d              （n_i 跟著 A 轉：δn = δθ × n → δg = δθ · (n × d)）
        x_B :  +n_i
        θ_B :  0
    完整的切線還有一項 k g_i ∇²g_i，因為 g_i 收斂後很小（= 力 / k），這裡省略。
    省略只會讓 Newton 多疊代幾次，不影響答案（答案由殘差 = 0 決定）。

罰函數 k 越大越接近「完全不能分開」，誤差 g = 力 / k。
適用範圍：滑動量 s 遠小於頭帶曲率半徑 R 時準確（誤差約 s² / 2R）。
=============================================================================
"""
import numpy as np


def _tangents(points):
    """折線各點的單位切線（中間點用前後點的差）。"""
    t = np.gradient(np.asarray(points, float), axis=0)
    return t / np.linalg.norm(t, axis=1)[:, None]


class SlidingPairs:
    """一組滑動節點對。

    pairs   : [(A, B), ...]，A 為頭帶節點、B 為 frame 節點（Model 中的節點編號）
    t0      : 每個 A 的初始切線 (n, 3)
    side0   : 每個 A 的初始平面外方向 (n, 3)（頭帶寬度方向，例如 (0, 1, 0)）
    k       : 罰函數勁度（N/mm）
    lateral : 是否也約束平面外方向 n2
    """

    def __init__(self, pairs, X0, t0, side0, k, lateral=True):
        self.pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        n = len(self.pairs)
        t0 = np.broadcast_to(np.asarray(t0, float), (n, 3))
        side0 = np.broadcast_to(np.asarray(side0, float), (n, 3))
        self.t0 = t0 / np.linalg.norm(t0, axis=1)[:, None]
        n2 = side0 - np.sum(side0 * self.t0, axis=1)[:, None] * self.t0
        self.n2_0 = n2 / np.linalg.norm(n2, axis=1)[:, None]
        self.n1_0 = np.cross(self.t0, self.n2_0)
        self.k = float(k)
        self.lateral = lateral
        A, B = self.pairs.T
        d0 = X0[B] - X0[A]
        self.g0 = np.stack([np.sum(d0 * self.n1_0, 1), np.sum(d0 * self.n2_0, 1)], axis=1)
        self.s0 = np.sum(d0 * self.t0, 1)

    @classmethod
    def from_headband(cls, model, band_nodes, pairs, k, side=(0, 1, 0), lateral=True):
        """切線由頭帶節點座標自動算。band_nodes：頭帶中心線節點編號（依序）。"""
        band_nodes = list(band_nodes)
        tang = _tangents(model.nodes[band_nodes])
        t0 = [tang[band_nodes.index(a)] for a, _ in pairs]
        return cls(pairs, model.nodes, t0, side, k, lateral)

    # ------------------------------------------------------------------
    def _directions(self, R):
        A = self.pairs[:, 0]
        RA = R[A]
        t = np.einsum("nij,nj->ni", RA, self.t0)
        n1 = np.einsum("nij,nj->ni", RA, self.n1_0)
        n2 = np.einsum("nij,nj->ni", RA, self.n2_0)
        return t, n1, n2

    def gaps(self, x, R):
        """(n, 2) 法向間隙 [g1, g2] 與 (n,) 滑動量 s。"""
        A, B = self.pairs.T
        d = x[B] - x[A]
        t, n1, n2 = self._directions(R)
        g = np.stack([np.sum(d * n1, 1), np.sum(d * n2, 1)], axis=1) - self.g0
        s = np.sum(d * t, 1) - self.s0
        return g, s

    def forces(self, x, R):
        """每對節點的約束力（作用在 frame 節點 B 上，全域座標）(n, 3)。"""
        g, _ = self.gaps(x, R)
        _, n1, n2 = self._directions(R)
        F = -self.k * g[:, :1] * n1
        if self.lateral:
            F -= self.k * g[:, 1:] * n2
        return F

    def force_tangent(self, x, R, model):
        g, _ = self.gaps(x, R)
        _, n1, n2 = self._directions(R)
        f = np.zeros(model.n_dof)
        rows, cols, vals = [], [], []
        for p, (A, B) in enumerate(self.pairs):
            d = x[B] - x[A]
            idx = np.concatenate([model.dof(int(A), 0) + np.arange(6),
                                  model.dof(int(B), 0) + np.arange(3)])
            Ke = np.zeros((9, 9))
            normals = [(n1[p], g[p, 0])] + ([(n2[p], g[p, 1])] if self.lateral else [])
            for n, gi in normals:
                grad = np.concatenate([-n, np.cross(n, d), n])     # x_A, θ_A, x_B
                f[idx] += self.k * gi * grad
                Ke += self.k * np.outer(grad, grad)
            rows.append(np.repeat(idx, 9))
            cols.append(np.tile(idx, 9))
            vals.append(Ke.ravel())
        return f, (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals))
