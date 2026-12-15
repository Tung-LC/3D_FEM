"""快速夾持力分析（基礎版）：給 RD 用，取代 Excel 的夾持力計算。

=============================================================================
模型（半模型，左右對稱）
=============================================================================
座標：X = 左右（撐開方向），Y = 上下，Z = 前後。單位 mm、N、MPa。

         頭頂 (x = 0，對稱面)
          ●━━━━━━━━━━━━━━━━━━┓  頭戴：共旋轉梁（斷面可逐點不同）
          ┃                   ┃
          ┃  Frame（可省略）   ┃
          ┗━━━━━━━━━━━━━━┓    ┃
                          ┗━━━━●  ← 剛體起點 rigid_from（滑塊/鎖螺絲區，之後都是剛體）
                                ┃  剛性臂
                                ◎  耳罩轉軸 hinge：給定 X 位移（撐開），Y 位移與繞 Z 轉動放開

邊界條件：
    頭戴頭頂節點 ：6 個自由度全部固定（對稱 + 排除剛體運動）
    Frame 頭頂節點：ux = 0、θy = θz = 0（對稱）；uz、θx = 0（出平面）；uy 放開
                   → Frame 頭頂可以上下移動，只靠末端綁在頭戴上（同 LS-DYNA 的做法）
    轉軸節點     ：ux = 撐開量；uz、θx、θy = 0（出平面）；uy、θz 放開
                   → 等同耳罩靠在「無摩擦的平板」上：耳罩可以上下滑、可以繞轉軸轉

剛體：用勁度 = 頭戴最大勁度 × rigid_factor 的梁元素代替（同 fem3d.clamp）。
Frame 末端：用一根剛性梁綁到頭戴的 frame_tie 節點（預設最近的頭戴節點）。

ㄇ 斷面：建議用 curl_C（φ 隨曲率變化，見 fem3d.curling）；或固定的 EI_factor = φ。
蛇籠 Frame：EA_factor、EI_factor 為等效係數（蛇形彈簧段的 EA 遠小於實心斷面）。

求解：Newton-Raphson + 位移控制（fem3d.nonlinear.solve_nonlinear），撐開量分 n 步加上。

輸出（每一步）：
    夾持力 = 轉軸 X 方向反力（單側）
    轉軸上移量、轉軸處轉角（剛性臂的轉角）
    頭戴 / Frame 最大正向應力 σ = |N|/A + |M|/W（只算平面內彎矩），可與降伏強度比較
    Frame 頭頂軸力（Frame 被拉長時為正）
=============================================================================
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .core import Model
from .elements import FrameGroup
from .materials import shear_modulus
from .curling import CurlingFrameGroup
from .nonlinear import CorotFrame, solve_nonlinear
from .rotations import exp_so3
from .sections import rectangle

GF = 0.00980665          # 1 gf = 0.00980665 N
REF = (0.0, 0.0, 1.0)    # 斷面方位參考向量：前後方向 Z（局部 y = Z → EIy 為平面內彎曲）


# =============================================================================
# 一條梁（頭戴或 Frame）
# =============================================================================
@dataclass
class BeamLine:
    """沿中心線的梁。節點值（A、I…）在元素上取兩端平均。

    points : (n, 3) 從頭頂（x ≈ 0）到末端
    A      : 面積
    I_bend : 平面內彎曲（撐開方向）的慣性矩
    I_lat  : 側向（前後方向）的慣性矩
    J      : 扭轉常數
    c      : 平面內最外纖維到形心的距離（算應力用；nan = 不算）
    """
    points: np.ndarray
    A: np.ndarray
    I_bend: np.ndarray
    I_lat: np.ndarray
    J: np.ndarray
    c: np.ndarray
    E: float
    nu: float
    yield_strength: float | None = None
    EA_factor: float = 1.0
    EI_factor: float = 1.0
    curl_C: float = 0.0          # > 0：平面內 EI × φ(κ) = 1/(1 + C κ²)（斷面捲曲，見 fem3d.curling）
    elem: dict | None = None     # 逐元素的值（長度 n-1），覆蓋節點平均：A、I_bend、I_lat、J、c、E
                                 # （Creo AutoSection／Excel 是「每個元素一組 A、I、E」）

    @classmethod
    def from_arrays(cls, points, E, nu, *, b=None, h=None, A=None, I_bend=None, I_lat=None,
                    J=None, c=None, **kw):
        """兩種斷面輸入：(b, h) 矩形；或 (A, I_bend[, I_lat, J, c]) 任意斷面。"""
        P = np.asarray(points, float)
        if P.shape[1] == 2:
            P = np.column_stack([P, np.zeros(len(P))])
        n = len(P)
        full = lambda v: None if v is None else np.broadcast_to(np.asarray(v, float), (n,)).copy()  # noqa: E731
        if b is not None and h is not None:
            s = rectangle(full(b), full(h))
            A, I_bend, I_lat, J = s.A, s.Iy, s.Iz, s.J
            c = full(h) / 2 if c is None else c
        elif A is None or I_bend is None:
            raise ValueError("斷面需要 (b, h) 或 (A, I_bend)")
        A, I_bend = full(A), full(I_bend)
        I_lat = I_bend.copy() if I_lat is None else full(I_lat)     # 平面問題中不影響結果
        if J is None:                                               # 用等 A、I 的矩形估計
            h_eq = np.sqrt(12 * I_bend / A)
            J = rectangle(A / h_eq, h_eq).J
        c = np.full(n, np.nan) if c is None else full(c)
        return cls(P, A, I_bend, full(I_lat), full(J), c, float(E), float(nu), **kw)

    @classmethod
    def from_elements(cls, points, E, nu, *, A, I_bend, c=None, I_lat=None, J=None, **kw):
        """逐元素輸入（元素 i 連接點 i → i+1）：A、I_bend、c、E 都可以是長度 n-1 的陣列。

        節點值（只供參考、畫圖）取相鄰元素平均；勁度與應力用逐元素的值。
        E 為陣列時，BeamLine.E 存平均值（不參與計算）。
        """
        P = np.asarray(points, float)
        if P.shape[1] == 2:
            P = np.column_stack([P, np.zeros(len(P))])
        ne = len(P) - 1
        full = lambda v: np.broadcast_to(np.asarray(v, float), (ne,)).copy()  # noqa: E731
        A, I_bend = full(A), full(I_bend)
        I_lat = I_bend.copy() if I_lat is None else full(I_lat)
        if J is None:
            h_eq = np.sqrt(12 * I_bend / A)
            J = rectangle(A / h_eq, h_eq).J
        c = np.full(ne, np.nan) if c is None else full(c)
        Ee = full(E)
        elem = dict(A=A, I_bend=I_bend, I_lat=I_lat, J=full(J), c=c, E=Ee)
        to_node = lambda v: np.r_[v[0], 0.5 * (v[:-1] + v[1:]), v[-1]]  # noqa: E731
        return cls(P, to_node(A), to_node(I_bend), to_node(I_lat), to_node(elem["J"]),
                   to_node(c), float(Ee.mean()), float(nu), elem=elem, **kw)

    @classmethod
    def from_csv(cls, path, E, nu, **kw):
        """讀 CSV（第一列欄位名稱）：x, y[, z] + 斷面欄位 (b, h) 或 (A, I_bend[, I_lat, J, c])。"""
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        head = [s.strip() for s in rows[0]]
        data = np.array([[float(v) for v in r] for r in rows[1:] if r and r[0].strip()])
        col = {k: data[:, i] for i, k in enumerate(head)}
        pts = np.column_stack([col["x"], col["y"], col.get("z", np.zeros(len(data)))])
        sec = {k: col[k] for k in ("b", "h", "A", "I_bend", "I_lat", "J", "c") if k in col}
        return cls.from_arrays(pts, E, nu, **sec, **kw)

    def with_top(self):
        """若第一點不在對稱面上（x ≠ 0），在 x = 0 補一點（同高度，切線水平）。"""
        if abs(self.points[0, 0]) < 1e-9:
            return self
        p0 = self.points[0].copy()
        p0[0] = 0.0
        ins = lambda v: np.r_[v[:1], v]  # noqa: E731
        elem = None if self.elem is None else {k: ins(v) for k, v in self.elem.items()}
        return BeamLine(np.vstack([p0, self.points]), ins(self.A), ins(self.I_bend),
                        ins(self.I_lat), ins(self.J), ins(self.c), self.E, self.nu,
                        self.yield_strength, self.EA_factor, self.EI_factor, self.curl_C, elem)

    def element_props(self):
        """元素（相鄰兩點）的勁度與應力用斷面性質：有 elem 用逐元素值，否則取兩端節點平均。"""
        e = self.elem or {}
        m = lambda k, v: np.asarray(e[k], float) if k in e else 0.5 * (v[:-1] + v[1:])  # noqa: E731
        ne = len(self.points) - 1
        E = np.asarray(e["E"], float) if "E" in e else np.full(ne, self.E)
        A, Ib, Il, J, c = (m("A", self.A), m("I_bend", self.I_bend), m("I_lat", self.I_lat),
                           m("J", self.J), m("c", self.c))
        G = shear_modulus(E, self.nu)
        return dict(EA=self.EA_factor * E * A, GJ=G * J, EIy=self.EI_factor * E * Ib,
                    EIz=E * Il, A=A, W=Ib / c)


# =============================================================================
# 結果
# =============================================================================
@dataclass
class QuickResult:
    spread: np.ndarray          # 每側撐開量（轉軸處）
    opening: np.ndarray         # 左右轉軸距離
    force: np.ndarray           # 單側夾持力 [N]
    hinge_dy: np.ndarray        # 轉軸上移量
    hinge_rot: np.ndarray       # 剛性臂轉角 [rad]（繞 Z）
    band_stress: np.ndarray     # 頭戴最大正向應力
    frame_stress: np.ndarray    # Frame 最大正向應力（無 Frame 為 nan）
    frame_axial: np.ndarray     # Frame 頭頂軸力（拉為正）
    shapes: list = field(default_factory=list)   # 每步 (頭戴座標, Frame 座標, 剛性臂座標)
    band_rot: list = field(default_factory=list)  # 每步頭戴各節點繞 Z 的轉角 [rad]（畫變形實體用）

    @property
    def force_gf(self):
        return self.force / GF

    def table(self):
        head = "撐開/側[mm]  開口[mm]  夾持力[N]  夾持力[gf]  轉軸上移[mm]  轉角[deg]  頭戴σ[MPa]  Frameσ[MPa]  Frame軸力[N]"
        lines = [head]
        for i in range(len(self.spread)):
            lines.append(f"{self.spread[i]:10.2f} {self.opening[i]:9.2f} {self.force[i]:10.3f} "
                         f"{self.force_gf[i]:10.1f} {self.hinge_dy[i]:12.2f} "
                         f"{np.degrees(self.hinge_rot[i]):10.2f} {self.band_stress[i]:10.1f} "
                         f"{self.frame_stress[i]:11.1f} {self.frame_axial[i]:12.2f}")
        return "\n".join(lines)

    def to_csv(self, path):
        cols = ["spread", "opening", "force_N", "force_gf", "hinge_dy", "hinge_rot_deg",
                "band_stress", "frame_stress", "frame_axial_N"]
        vals = [self.spread, self.opening, self.force, self.force_gf, self.hinge_dy,
                np.degrees(self.hinge_rot), self.band_stress, self.frame_stress, self.frame_axial]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in np.column_stack(vals):
                w.writerow([f"{v:.6g}" for v in row])


# =============================================================================
# 模型
# =============================================================================
@dataclass
class QuickClamp:
    band: BeamLine
    hinge: np.ndarray                    # 耳罩轉軸位置 (x, y[, z])
    rigid_from: int | None = None        # 頭戴從這個節點以後視為剛體（None = 末端）
    frame: BeamLine | None = None
    frame_tie: int | None = None         # Frame 末端綁在哪個頭戴節點（None = 最近的）
    rigid_factor: float = 1e3

    def __post_init__(self):
        self.band = self.band.with_top()
        if self.frame is not None:
            self.frame = self.frame.with_top()
        h = np.asarray(self.hinge, float)
        self.hinge = np.r_[h, 0.0] if h.size == 2 else h

    # ------------------------------------------------------------------
    def nearest_band_node(self, p):
        p = np.asarray(p, float)
        p = np.r_[p, 0.0] if p.size == 2 else p
        return int(np.argmin(np.linalg.norm(self.band.points - p, axis=1)))

    def build(self):
        """建立 Model；回傳 (model, 資訊 dict)。節點：頭戴 → 轉軸 → Frame。"""
        bd = self.band
        nb = len(bd.points)
        r = nb - 1 if self.rigid_from is None else int(self.rigid_from) % nb
        same = r == nb - 1 and np.linalg.norm(self.hinge - bd.points[-1]) < 1e-6
        ih = nb - 1 if same else nb                # 轉軸節點（轉軸就在頭戴末端時共用節點）
        nodes = [bd.points] if same else [bd.points, self.hinge[None]]
        if self.frame is not None:
            f0 = ih + 1
            nf = len(self.frame.points)
            nodes.append(self.frame.points)
        m = Model(np.vstack(nodes), 6)

        pb = bd.element_props()
        k_r = self.rigid_factor * max(pb["EA"].max(), pb["EIy"].max(), pb["EIz"].max())

        # 頭戴可變形段：元素 0 .. r-1
        conn = np.column_stack([np.arange(r), np.arange(1, r + 1)])
        sel = slice(0, r)
        g_band = m.add_group(self._group(bd, conn, pb, sel, m.nodes))
        # 剛體：頭戴 r → 末端 → 轉軸，以及 Frame 末端 → 頭戴
        rigid = [(i, i + 1) for i in range(r, nb - 1)] + ([] if same else [(nb - 1, ih)])
        g_frame, tie = None, None
        if self.frame is not None:
            pf = self.frame.element_props()
            conn_f = np.column_stack([np.arange(nf - 1), np.arange(1, nf)]) + f0
            g_frame = m.add_group(self._group(self.frame, conn_f, pf, slice(None), m.nodes))
            tie = self.nearest_band_node(self.frame.points[-1]) if self.frame_tie is None \
                else int(self.frame_tie)
            rigid.append((f0 + nf - 1, tie))
        if rigid:
            m.add_group(FrameGroup(rigid, k_r, k_r, k_r, k_r, REF))

        # 邊界條件
        m.fix(0, [0, 1, 2, 3, 4, 5], 0.0)
        if self.frame is not None:
            m.fix(f0, [0, 2, 3, 4, 5], 0.0)
        m.fix(ih, [2, 3, 4], 0.0)
        info = dict(nb=nb, r=r, hinge=ih, g_band=g_band, g_frame=g_frame,
                    frame=None if self.frame is None else (f0, nf), tie=tie)
        return m, info

    @staticmethod
    def _group(line, conn, p, sel, nodes):
        """一般梁，或 curl_C > 0 時 EI 隨曲率變化的梁。"""
        args = (conn, p["EA"][sel], p["GJ"][sel], p["EIy"][sel], p["EIz"][sel], REF)
        if line.curl_C > 0:
            return CurlingFrameGroup(*args, C=line.curl_C, nodes=nodes,
                                     A=p["A"][sel], Wy=p["W"][sel])
        return FrameGroup(*args, A=p["A"][sel], Wy=p["W"][sel])

    # ------------------------------------------------------------------
    @staticmethod
    def _stress(model, group, x, R):
        """共旋轉梁的最大正向應力與頭頂軸力。"""
        if group is None:
            return np.nan, np.nan
        el = getattr(group, "corot_class", CorotFrame)(group, model.nodes)
        smax, N0 = 0.0, np.nan
        for e, (i, j) in enumerate(group.conn):
            f = el.end_forces(e, x[[i, j]], R[[i, j]])     # [N, Mx1, My1, Mz1, Mx2, My2, Mz2]
            if e == 0:
                N0 = f[0]
            if group.Wy is not None and np.isfinite(group.Wy[e]):
                s = abs(f[0]) / group.A[e] + max(abs(f[2]), abs(f[5])) / group.Wy[e]
                smax = max(smax, s)
        if group.Wy is None or not np.all(np.isfinite(group.Wy)):
            smax = np.nan if smax == 0.0 else smax
        return smax, N0

    def run(self, spread, n_steps=20, verbose=False, contact=None, **kw):
        """每側在轉軸處撐開 spread（mm），分 n_steps 步。

        contact：make(info) → 接觸物件（例如平板壓耳墊，fem3d.contact.RigidPadContact）。
                 給的話轉軸不給定位移，由平板移動撐開，夾持力 = 接觸力合計（X 方向），spread 不使用。
        """
        m, info = self.build()
        ih = info["hinge"]
        contacts = ()
        if contact is None:
            m.fix(ih, 0, float(spread))
        else:
            contacts = (contact(info),)
        res = solve_nonlinear(m, n_steps=n_steps, verbose=verbose, contacts=contacts, **kw)
        self.last_info, self.last_steps = info, res.steps

        X0 = m.nodes
        out = {k: [0.0] for k in ("spread", "force", "dy", "rot")}
        sb, sf, nf_ = [0.0], [0.0 if self.frame is not None else np.nan], \
            [0.0 if self.frame is not None else np.nan]
        shapes = [self._shape(X0, info)]
        rots = [np.zeros(info["nb"])]
        for st in res.steps:
            x = X0 + st.u
            R = exp_so3(st.rot)
            out["spread"].append(st.u[ih, 0])
            if contact is None:
                out["force"].append(st.reactions[m.dof(ih, 0)])     # 轉軸給定位移處的反力
            else:
                out["force"].append(st.contact_forces[0][:, 0].sum())  # 平板給的力（X）
            out["dy"].append(st.u[ih, 1])
            out["rot"].append(st.rot[ih, 2])
            s, _ = self._stress(m, info["g_band"], x, R)
            sb.append(s)
            s, N0 = self._stress(m, info["g_frame"], x, R)
            sf.append(s)
            nf_.append(N0)
            shapes.append(self._shape(x, info))
            rots.append(st.rot[:info["nb"], 2].copy())
        if len(sb) > 1 and np.all(np.isnan(sb[1:])):     # 沒有 c → 不算應力
            sb[0] = np.nan
        sp = np.array(out["spread"])
        return QuickResult(sp, 2 * (self.hinge[0] + sp), np.array(out["force"]),
                           np.array(out["dy"]), np.array(out["rot"]), np.array(sb),
                           np.array(sf), np.array(nf_), shapes, rots)

    def _shape(self, x, info):
        band = x[:info["nb"]]
        arm = x[[info["r"], info["hinge"]]]
        frame = None
        if info["frame"] is not None:
            f0, nf = info["frame"]
            frame = x[f0:f0 + nf]
        return band, frame, arm


# =============================================================================
# 輸入檔（TOML）與命令列
# =============================================================================
def load_case(path):
    """讀 TOML 輸入檔，回傳 (QuickClamp, 撐開量, 步數)。CSV 路徑相對於 TOML 所在資料夾。"""
    import tomllib

    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    base = path.parent

    def line(sec):
        kw = dict(yield_strength=sec.get("yield"), EA_factor=sec.get("EA_factor", 1.0),
                  EI_factor=sec.get("EI_factor", 1.0), curl_C=sec.get("curl_C", 0.0))
        return BeamLine.from_csv(base / sec["centerline"], sec["E"], sec["nu"], **kw)

    hb = cfg["headband"]
    band = line(hb)
    frame = line(cfg["frame"]) if "frame" in cfg else None
    q = QuickClamp(band, cfg["hinge"]["point"], frame=frame,
                   rigid_factor=cfg.get("solver", {}).get("rigid_factor", 1e3))
    if "rigid_from" in hb:
        q.rigid_from = q.nearest_band_node(hb["rigid_from"])
    if frame is not None and "tie_to" in cfg["frame"]:
        q.frame_tie = q.nearest_band_node(cfg["frame"]["tie_to"])
    ld = cfg["load"]
    if "target_opening" in ld:                       # 給目標開口（左右轉軸距離）
        spread = ld["target_opening"] / 2 - q.hinge[0]
    else:
        spread = ld["spread"]
    return q, float(spread), int(ld.get("steps", 20))


def plot(result: QuickResult, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(result.spread, result.force, "o-", ms=3)
    ax[0].set_xlabel("spread per side at hinge [mm]")
    ax[0].set_ylabel("clamping force per side [N]")
    ax[0].grid(alpha=0.3)
    sec = ax[0].secondary_yaxis("right", functions=(lambda f: f / GF, lambda g: g * GF))
    sec.set_ylabel("[gf]")
    n = len(result.shapes)
    for k in sorted({0, n // 2, n - 1}):
        band, frame, arm = result.shapes[k]
        col = plt.cm.viridis(k / max(n - 1, 1))
        for s in (1, -1):
            ax[1].plot(s * band[:, 0], band[:, 1], color=col, lw=2)
            ax[1].plot(s * arm[:, 0], arm[:, 1], color=col, lw=1, ls="--")
            if frame is not None:
                ax[1].plot(s * frame[:, 0], frame[:, 1], color=col, lw=1)
        ax[1].plot([arm[1, 0], -arm[1, 0]], [arm[1, 1]] * 2, "o", color=col, ms=4,
                   label=f"spread {result.spread[k]:.1f} mm")
    ax[1].set_aspect("equal")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    ax[1].set_title("shape (thick: headband, thin: frame, dashed: rigid arm)", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("用法：python -m fem3d.quick 輸入檔.toml")
        return 1
    path = Path(argv[0])
    q, spread, steps = load_case(path)
    print(f"撐開量（每側，轉軸處）= {spread:.2f} mm，{steps} 步")
    res = q.run(spread, n_steps=steps)
    print(res.table())
    for name, line, s in (("頭戴", q.band, res.band_stress), ("Frame", q.frame, res.frame_stress)):
        if line is not None and line.yield_strength and np.nanmax(s) > line.yield_strength:
            print(f"警告：{name}最大應力 {np.nanmax(s):.1f} MPa 超過降伏 {line.yield_strength} MPa，"
                  "實際夾持力會比彈性分析低")
    stem = path.with_suffix("")
    res.to_csv(f"{stem}_result.csv")
    plot(res, f"{stem}_result.png", path.stem)
    print(f"輸出：{stem}_result.csv、{stem}_result.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
