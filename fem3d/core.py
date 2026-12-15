"""有限元素核心：節點、自由度編號、組裝、邊界條件、求解。

整體流程和原本 MATLAB 版 FEM_BigHW_NEW.m 相同：

    節點/元素輸入 → 元素勁度 ke → EFT 對應 → 組裝 K → 套邊界條件 → 解 K u = F → 後處理

和 MATLAB 版的差異：
1. 編號從 0 開始（Python 慣例）。節點 a 的第 d 個自由度 = a * dof_per_node + d。
2. 整體 K 用稀疏矩陣（scipy.sparse）儲存，數萬個自由度也能解。
3. 邊界條件不用「對角設 1」，而是把自由度分成「自由 f」與「給定 p」兩組：

       [K_ff K_fp] [u_f]   [F_f]
       [K_pf K_pp] [u_p] = [F_p + R_p]

   先解 K_ff u_f = F_f - K_fp u_p，再由 R = K u - F 求反力。
   好處是可以給「非零位移」，例如「耳罩往外撐開 10 mm」，反力就是夾持力。
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Model:
    """一個有限元素模型。

    Parameters
    ----------
    nodes : (N, 3) array
        節點座標 [x, y, z]，第 i 列就是節點 i（0 起算）。
    dof_per_node : int
        每個節點的自由度數。桁架／實體 = 3 (u, v, w)，構架 = 6 (u, v, w, θx, θy, θz)。
    """

    def __init__(self, nodes, dof_per_node: int):
        self.nodes = np.asarray(nodes, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError("nodes 必須是 (N, 3) 的座標陣列")
        self.dof_per_node = int(dof_per_node)
        self.n_nodes = len(self.nodes)
        self.n_dof = self.n_nodes * self.dof_per_node

        self.groups = []                    # 元素群組（桁架、構架、實體…）
        self.F = np.zeros(self.n_dof)       # 外力向量
        self._prescribed = {}               # {全域自由度: 給定位移}

        self.K = None                       # 組裝後的整體勁度（稀疏）
        self.u = None                       # 解出的位移
        self.reactions = None               # 反力（只有給定自由度處非零）

    # ------------------------------------------------------------------
    # 自由度編號（對應 MATLAB 版的 Function_EFT）
    # ------------------------------------------------------------------
    def dof(self, node: int, d: int) -> int:
        """節點 node 的第 d 個自由度的全域編號。"""
        return node * self.dof_per_node + d

    def eft(self, conn) -> np.ndarray:
        """Element Freedom Table：元素節點 → 元素自由度在整體中的位置。

        元素第 i 個節點的第 d 個自由度，在元素矩陣中排在 i*dof_per_node + d，
        對應到整體編號 conn[i]*dof_per_node + d。
        """
        conn = np.asarray(conn, dtype=int)
        n = self.dof_per_node
        return (conn[:, None] * n + np.arange(n)[None, :]).ravel()

    # ------------------------------------------------------------------
    # 輸入：元素、邊界條件、外力
    # ------------------------------------------------------------------
    def add_group(self, group):
        if group.dof_per_node != self.dof_per_node:
            raise ValueError(
                f"元素群組每節點 {group.dof_per_node} 個自由度，"
                f"但模型設定為 {self.dof_per_node}")
        if np.max(group.conn) >= self.n_nodes:
            raise ValueError("元素連接到不存在的節點")
        self.groups.append(group)
        return group

    def fix(self, nodes, dofs, value: float = 0.0):
        """給定位移邊界條件。nodes、dofs 可為單一整數或串列。value 可非零。"""
        for a in np.atleast_1d(nodes):
            for d in np.atleast_1d(dofs):
                self._prescribed[self.dof(int(a), int(d))] = float(value)

    def add_force(self, node: int, d: int, value: float):
        self.F[self.dof(node, d)] += value

    # ------------------------------------------------------------------
    # 組裝（對應 MATLAB 版「把 local 的 K 對應著 EFT 放入 Global」的雙迴圈）
    # ------------------------------------------------------------------
    def assemble(self) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for g in self.groups:
            for e, conn in enumerate(g.conn):
                ke = g.stiffness(e, self.nodes[conn])
                idx = self.eft(conn)
                m = len(idx)
                # 等同 K[idx[i], idx[j]] += ke[i, j]；COO 格式重複的位置會自動相加
                rows.append(np.repeat(idx, m))
                cols.append(np.tile(idx, m))
                vals.append(ke.ravel())
        if not rows:
            raise RuntimeError("模型沒有任何元素")
        K = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n_dof, self.n_dof)).tocsr()
        self.K = K
        return K

    # ------------------------------------------------------------------
    # 求解
    # ------------------------------------------------------------------
    def solve(self) -> np.ndarray:
        K = self.assemble()
        p = np.array(sorted(self._prescribed), dtype=int)
        u_p = np.array([self._prescribed[i] for i in p])
        f = np.setdiff1d(np.arange(self.n_dof), p)

        u = np.zeros(self.n_dof)
        u[p] = u_p
        if len(f):
            K_ff = K[f][:, f].tocsc()
            rhs = self.F[f] - K[f][:, p] @ u_p
            with warnings.catch_warnings():
                warnings.simplefilter("error", spla.MatrixRankWarning)
                try:
                    u[f] = spla.spsolve(K_ff, rhs)
                except spla.MatrixRankWarning:
                    raise RuntimeError(
                        "整體勁度矩陣奇異：邊界條件不足以拘束剛體運動"
                        "（3D 需拘束 3 個平移 + 3 個旋轉），或有節點沒接到元素。")
            if not np.all(np.isfinite(u)):
                raise RuntimeError("求解結果含 NaN/Inf，請檢查邊界條件。")

        self.u = u
        self.reactions = np.zeros(self.n_dof)
        self.reactions[p] = (K @ u - self.F)[p]
        return u

    # ------------------------------------------------------------------
    # 後處理輔助
    # ------------------------------------------------------------------
    def nodal(self, vec=None) -> np.ndarray:
        """把長度 n_dof 的向量整理成 (N, dof_per_node)。"""
        v = self.u if vec is None else vec
        return v.reshape(self.n_nodes, self.dof_per_node)

    def reaction_sum(self, nodes, d: int) -> float:
        """一組節點在方向 d 的反力總和（例如耳罩端的夾持力）。"""
        return float(sum(self.reactions[self.dof(int(a), d)] for a in np.atleast_1d(nodes)))
