"""幾何非線性（大變形）分析：共旋轉梁元素 + Newton-Raphson 平衡疊代。

=============================================================================
1. 為什麼小變形不夠
=============================================================================
線性分析假設「變形後的幾何 ≈ 變形前」，所以 K 只算一次。頭戴撐開時中心線會明顯改變，
彎矩的力臂也跟著改變，夾持力和撐開量不再成正比。

你 Excel 的做法：把外力切成 100 份，每份用「目前座標」重建 K、解一次、更新座標。
這是正確方向（更新幾何），但每一步只解一次、沒有檢查平衡，誤差會一步步累積
（數值方法上稱為「前向 Euler」），要切很細才會準。

這裡的做法：每一步都「疊代到平衡」才前進（Newton-Raphson）：

    對每個載重步 λ（例如撐開量的 1/20、2/20、…）：
        重複：
            1. 由目前的變形狀態算出每個元素的內力 f_int（精確，不做小變形近似）
            2. 殘差 r = 外力 − 內力（在自由自由度上）
            3. 若 |r| 夠小 → 平衡了，進入下一步
            4. 否則解 K_t Δu = r（K_t 為切線勁度），更新位置與轉角，回到 1

答案由「殘差 = 0」決定，所以步數只影響收斂難易，不影響精度。

=============================================================================
2. 共旋轉（corotational）梁元素
=============================================================================
想法：大變形 = 「大的剛體移動 + 轉動」+「小的彈性變形」。
每個元素跟著自己一起移動、轉動一個局部座標（共旋轉座標），
在這個座標裡變形很小，直接用原本線性梁的勁度。

    (a) 目前的弦向量 e1 = (x2 − x1) / l
    (b) 斷面方位：取兩端節點目前的「寬度方向」平均 q，
        e3 = e1 × q（正規化），e2 = e3 × e1，E = [e1 e2 e3]
    (c) 局部變形（7 個）：
            軸向伸長        u = l − L0
            節點 a 的局部轉角 θa = log( Eᵀ · R_a · E0 )      a = 1, 2（各 3 個分量）
        R_a 是節點 a 的旋轉矩陣，E0 是元素的初始局部座標。
        剛體運動時 E 跟著轉，Eᵀ R_a E0 = I，θa = 0 → 沒有內力。
    (d) 局部內力 f_l = k7 · d，k7 是線性梁 12×12 勁度中對應這 7 個變形的部分
    (e) 轉回全域：f_int = Bᵀ f_l，B = ∂d/∂(節點位移、節點轉角)

B 和切線勁度 K_t = ∂f_int/∂u 用「數值微分」求：把每個自由度推一點點，看 d 和 f 怎麼變。
好處是公式簡單、不容易寫錯；代價是 K_t 有約 1e-6 的相對誤差，
但這只會讓 Newton 疊代多跑一兩次，不影響答案（答案由精確的 f_int 決定）。
=============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .elements.frame3d import FrameGroup, local_axes, local_stiffness
from .rotations import exp_so3, log_so3

# 線性梁 12×12 中，共旋轉局部變形 [u2, θx1, θy1, θz1, θx2, θy2, θz2] 的位置
_K7_IDX = [6, 3, 4, 5, 9, 10, 11]
_H_INNER = 1e-6     # 算 B 的數值微分步長（轉角：rad；位移：× 元素長度）
_H_OUTER = 1e-4     # 算 K_t 的數值微分步長（同上）


class CorotFrame:
    """把 FrameGroup 包成共旋轉元素（斷面、材料、ref 都沿用 FrameGroup）。"""

    def __init__(self, group: FrameGroup, nodes0):
        self.group = group
        self.conn = group.conn
        ne = len(self.conn)
        self.L0 = np.empty(ne)
        self.E0 = np.empty((ne, 3, 3))      # 初始局部座標（每一欄為一個軸）
        self.k7 = np.empty((ne, 7, 7))
        for e, (i, j) in enumerate(self.conn):
            L, lam = local_axes(nodes0[i], nodes0[j], group.ref[e])
            self.L0[e] = L
            self.E0[e] = lam.T
            k = local_stiffness(L, group.EA[e], group.GJ[e], group.EIy[e], group.EIz[e])
            self.k7[e] = k[np.ix_(_K7_IDX, _K7_IDX)]

    # ---------------------------------------------------------------
    def local_deformation(self, e, x, R):
        """x: (..., 2, 3) 兩端節點位置；R: (..., 2, 3, 3) 兩端旋轉矩陣 → d: (..., 7)"""
        E0 = self.E0[e]
        d12 = x[..., 1, :] - x[..., 0, :]
        l = np.linalg.norm(d12, axis=-1)
        e1 = d12 / l[..., None]
        q = 0.5 * (R[..., 0, :, :] @ E0[:, 1] + R[..., 1, :, :] @ E0[:, 1])
        e3 = np.cross(e1, q)
        e3 /= np.linalg.norm(e3, axis=-1)[..., None]
        e2 = np.cross(e3, e1)
        E = np.stack([e1, e2, e3], axis=-1)               # (..., 3, 3)
        Et = np.swapaxes(E, -1, -2)
        th1 = log_so3(Et @ R[..., 0, :, :] @ E0)
        th2 = log_so3(Et @ R[..., 1, :, :] @ E0)
        return np.concatenate([(l - self.L0[e])[..., None], th1, th2], axis=-1)

    def _steps(self, e, h):
        """12 個自由度的微分步長：位移用 h × 元素長度，轉角用 h（避免單位不同造成誤差）。"""
        L = self.L0[e]
        return np.array([h * L] * 3 + [h] * 3 + [h * L] * 3 + [h] * 3)

    @staticmethod
    def _perturb(x, R, D):
        """對狀態 (x, R) 施加多組擾動 D (..., 12)：位置相加、轉角用 exp 相乘。"""
        D = D.reshape(D.shape[:-1] + (2, 6))
        xs = x + D[..., :3]
        Rs = exp_so3(D[..., 3:]) @ R
        return xs, Rs

    def _force(self, e, x, R):
        """內力 f = Bᵀ k7 d，B 由中央差分求得。x、R 可帶任意前置維度。"""
        x = x - x[..., :1, :]           # 只有相對位置有意義，先扣掉節點 1 的座標以減少捨入誤差
        hv = self._steps(e, _H_INNER)
        D = np.concatenate([np.diag(hv), -np.diag(hv)])    # (24, 12)
        xs, Rs = self._perturb(x[..., None, :, :], R[..., None, :, :, :], D)
        ds = self.local_deformation(e, xs, Rs)            # (..., 24, 7)
        B = np.swapaxes((ds[..., :12, :] - ds[..., 12:, :]) / (2 * hv[:, None]), -1, -2)  # (..., 7, 12)
        d0 = self.local_deformation(e, x, R)
        fl = d0 @ self.k7[e].T
        return np.einsum("...ki,...k->...i", B, fl), d0, fl

    def force_tangent(self, e, x, R):
        """回傳 (f_int (12,), K_t (12,12))。K_t[:, j] = (f(+h e_j) − f(−h e_j)) / 2h"""
        x = x - x[:1]
        hv = self._steps(e, _H_OUTER)
        D = np.concatenate([np.diag(hv), -np.diag(hv)])
        xs, Rs = self._perturb(x[None], R[None], D)
        fs, _, _ = self._force(e, xs, Rs)                  # (24, 12)
        K = ((fs[:12] - fs[12:]) / (2 * hv)[:, None]).T
        f, _, _ = self._force(e, x, R)
        return f, K

    def end_forces(self, e, x, R):
        """局部內力 [N, Mx1, My1, Mz1, Mx2, My2, Mz2]（共旋轉座標下）。"""
        return self.local_deformation(e, x, R) @ self.k7[e].T


@dataclass
class StepResult:
    lam: float                 # 載重比例 0 → 1
    u: np.ndarray              # 節點位移 (N, 3)
    rot: np.ndarray            # 節點轉角（旋轉向量）(N, 3)
    reactions: np.ndarray      # 全部自由度的反力
    iterations: int
    contact_forces: list = field(default_factory=list)  # 每個接觸物件：(節點數, 3) 接觸力


@dataclass
class NonlinearResult:
    steps: list = field(default_factory=list)

    def reaction_history(self, model, nodes, d):
        """各步在一組節點、方向 d 的反力總和 → (λ 陣列, 反力陣列)"""
        idx = [model.dof(int(a), d) for a in np.atleast_1d(nodes)]
        lam = np.array([0.0] + [s.lam for s in self.steps])
        R = np.array([0.0] + [s.reactions[idx].sum() for s in self.steps])
        return lam, R


def solve_nonlinear(model, n_steps=20, tol=1e-8, max_iter=25, max_cuts=8, verbose=False,
                    contacts=(), stabilizers=(), constraints=()):
    """幾何非線性求解。

    contacts   ：接觸物件（例如 fem3d.contact.PlaneContact），會隨載重比例 λ 移動。
    constraints：與 λ 無關、會用到節點轉角的約束（例如 fem3d.sliding.SlidingPairs）。
    stabilizers：只加在切線矩陣、不產生力的穩定彈簧（例如自由轉軸，見 fem3d.clamp）。
                 答案由殘差 = 0 決定，所以它們只影響收斂速度，不影響答案。

    model 中所有元素群組必須是 FrameGroup（每節點 6 自由度）。
    model.fix(...) 的給定位移、model.add_force(...) 的外力，都從 0 線性增加到給定值，
    分 n_steps 步。不收斂時該步自動切半重試（每步最多 max_cuts 次）；
    之後收斂順利時步長會逐漸放大回 1/n_steps。

    收斂條件（滿足其一）：
        |殘差| ≤ tol × max(|外力|, |反力|, |內力|)
        或 上一次修正量 |Δu| ≤ 1e-10 × 模型尺寸（已到電腦浮點數的極限，載重極小時會用到）

    完成後 model.u、model.reactions 為最後一步的結果（轉角自由度存旋轉向量）。
    回傳 NonlinearResult（每一步的結果，可畫力量-位移曲線）。
    """
    if model.dof_per_node != 6 or not all(isinstance(g, FrameGroup) for g in model.groups):
        raise ValueError("目前大變形分析只支援 FrameGroup（3D 梁）")

    X0 = model.nodes
    N, ndof = model.n_nodes, model.n_dof
    elems = [getattr(g, "corot_class", CorotFrame)(g, X0) for g in model.groups]   # 群組可指定元素類別

    p = np.array(sorted(model._prescribed), dtype=int)
    p_target = np.array([model._prescribed[i] for i in p])
    f_dofs = np.setdiff1d(np.arange(ndof), p)
    F_total = model.F.copy()

    # 狀態：節點位置 x、節點旋轉矩陣 R、已施加的給定位移
    x = X0.copy()
    R = np.tile(np.eye(3), (N, 1, 1))
    p_applied = np.zeros(len(p))

    def assemble(lam_now):
        rows, cols, vals = [], [], []
        f_int = np.zeros(ndof)
        for c in contacts:                       # 接觸：當作額外的「內力」（= −接觸力）
            if getattr(c, "uses_rotation", False):
                fc, (rc, cc, vc) = c.force_tangent(x, lam_now, model, R)
            else:
                fc, (rc, cc, vc) = c.force_tangent(x, lam_now, model)
            f_int += fc
            rows.append(rc)
            cols.append(cc)
            vals.append(vc)
        for c in constraints:                    # 罰函數約束：同樣當作額外內力
            fc, (rc, cc, vc) = c.force_tangent(x, R, model)
            f_int += fc
            rows.append(rc)
            cols.append(cc)
            vals.append(vc)
        for st in stabilizers:                   # 只有勁度、沒有力
            rc, cc, vc = st.tangent(x, R, model)
            rows.append(rc)
            cols.append(cc)
            vals.append(vc)
        for ce in elems:
            for e, conn in enumerate(ce.conn):
                fe, Ke = ce.force_tangent(e, x[conn], R[conn])
                idx = model.eft(conn)
                f_int[idx] += fe
                rows.append(np.repeat(idx, 12))
                cols.append(np.tile(idx, 12))
                vals.append(Ke.ravel())
        K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ndof, ndof)).tocsr()
        return f_int, K

    def update(du):
        nonlocal x, R
        dU = du.reshape(N, 6)
        x = x + dU[:, :3]
        R = exp_so3(dU[:, 3:]) @ R

    result = NonlinearResult()
    du_floor = 1e-10 * max(np.ptp(X0, axis=0).max(), 1e-12)
    dlam_max = 1.0 / n_steps
    lam, dlam = 0.0, dlam_max
    cuts = 0
    while lam < 1.0 - 1e-12:
        dlam = min(dlam, 1.0 - lam)
        lam_new = lam + dlam
        saved = (x.copy(), R.copy(), p_applied.copy())

        dp = lam_new * p_target - p_applied             # 這一步要加的給定位移
        F_ext = lam_new * F_total
        converged = False
        for it in range(1, max_iter + 1):
            f_int, K = assemble(lam_new)
            r = F_ext - f_int
            ref = max(np.linalg.norm(F_ext), np.linalg.norm(f_int[p]), np.linalg.norm(f_int), 1e-12)
            if it > 1 and (np.linalg.norm(r[f_dofs]) <= tol * ref or last_du <= du_floor):
                converged = True
                break
            du = np.zeros(ndof)
            du[p] = dp if it == 1 else 0.0
            rhs = r[f_dofs] - K[f_dofs][:, p] @ du[p]
            try:
                du[f_dofs] = spla.spsolve(K[f_dofs][:, f_dofs].tocsc(), rhs)
            except Exception:
                break
            if not np.all(np.isfinite(du)):
                break
            update(du)
            last_du = np.linalg.norm(du[f_dofs])
            if it == 1:
                p_applied = p_applied + dp

        if not converged:
            x, R, p_applied = saved
            cuts += 1
            if cuts > max_cuts:
                raise RuntimeError(f"λ = {lam:.4f} 處無法收斂（已切半 {max_cuts} 次）。"
                                   "可能是挫屈、邊界條件不足，或給定位移過大。")
            dlam /= 2
            if verbose:
                print(f"  λ={lam_new:.4f} 未收斂，步長減半為 {dlam:.4g}")
            continue

        lam = lam_new
        if cuts == 0:
            dlam = min(2 * dlam, dlam_max)       # 順利收斂 → 步長放大回原本大小
        cuts = 0
        reactions = np.zeros(ndof)
        reactions[p] = (f_int - F_ext)[p]
        rotvec = log_so3(R)
        cf = [c.forces(x, lam, R) if getattr(c, "uses_rotation", False) else c.forces(x, lam)
              for c in contacts]
        result.steps.append(StepResult(lam, x - X0, rotvec, reactions, it, cf))
        if verbose:
            print(f"  λ = {lam:.4f}，疊代 {it} 次")

    last = result.steps[-1]
    model.u = np.hstack([last.u, last.rot]).ravel()
    model.reactions = last.reactions
    model.nl_state = (x, R, elems)
    result.x, result.R = x, R
    return result
