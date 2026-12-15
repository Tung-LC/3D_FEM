"""整條半邊機構（頭戴 → 滑塊 → 吊架 → 耳罩）的快速夾持力：和 Excel、LS-DYNA 做同一件事。

=============================================================================
模型（同 Excel「夾持力有限元」的 30 點 / 29 元素，半模型）
=============================================================================
點的編號（Creo AutoSection 匯出的 X1..X30、Y1..Y30；1 起算）：

    1 ─ 2 ─ … ─ 27     可變形鏈：元素 i 連接點 i → i+1（i = 1..26），
                       每個元素一組 A（AREAi）、I（SECTIONi）、E（逐元素輸入，同 Excel）
    27 → 28 → 29 → 30  耳罩：剛體
         28 = 耳殼轉軸點；29、30 = 耳墊外形上的兩點（29 為施力點，29→30 為耳墊面方向）

    （一般化：最後 3 點是轉軸、耳墊點、耳墊點 2；前面的點都是可變形鏈。）

座標：X = 左右（撐開方向），Y = 上下；點 1 在頭頂（對稱面）。讀入時整體平移使 x1 = 0
（Excel 的半開口 = |x29 − x1| 也是相對點 1）。

兩種耳罩模式：

  free（預設，轉軸可轉；同 LS-DYNA 的 REVOLUTE）
      轉軸不傳彎矩，耳墊被平直的頭（牆）壓平 → 耳罩繞轉軸轉到 29→30 垂直。
      頭帶末端 27 → 轉軸 28 為剛性臂；轉軸 28：給定 X 位移，Y 位移與轉角放開
      （無摩擦平板：牆只給水平力，力的作用線可沿耳墊面移動，所以傳到轉軸只剩水平力）。
      耳墊點位置 = 轉軸 + R(δ)(p29 − p28)，δ 為讓 29→30 垂直的轉角（固定值）。

  locked（鎖定轉軸；同 Excel「鎖定旋角」）
      27 → 28 → 29 → 30 整個剛體；施力點 29：給定 X 位移，Y 位移與轉角放開（同 Excel）。
      用於沒有耳殼轉軸、或 ID 不希望耳罩轉動的設計。輸出耳罩角度（29→30 偏離垂直的角度）。

  注意：Excel 未鎖定時是「先轉好旋角、耳罩仍是剛體」，力在 29 → 轉軸會傳彎矩
  F·(y29 − y28)；真正可自由轉的轉軸（LS-DYNA）不傳彎矩。所以 free 模式和
  Excel 未鎖定的結果會不同，free 才是和 LS-DYNA 一致的做法。

輸出（同 Excel 首頁）：
    頭寬（開口）W = 2 × (x29 + 耳墊厚 × 壓縮率)        ← Excel J33（半邊 × 2）
    Hc = max(y) − y29 − hc_offset                       ← Excel J34（hc_offset =「Node1 到頭戴底部距離」）
    耳罩角度 = atan2(dy, dx) − 90°（29→30；0 = 垂直）    ← Excel G40
    夾持力 = 施力點的 X 方向反力（單側）

求解：fem3d.quick.QuickClamp（共旋轉梁 + Newton-Raphson，位移控制）。
=============================================================================
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .quick import GF, BeamLine, QuickClamp, QuickResult


# =============================================================================
# Creo 參數 CSV（AutoSection）
# =============================================================================
def _decode(raw: bytes) -> str:
    """Creo 匯出的 CSV 可能是 UTF-16（有 BOM）、UTF-8 或 Big5（cp950）。"""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8")
    for enc in ("utf-8", "cp950"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def read_params(path) -> dict[str, float]:
    """讀 Creo 參數表匯出（名稱, 類型, 值, …）→ {名稱(大寫): 數值}；不是數值的列略過。"""
    text = _decode(Path(path).read_bytes())
    out = {}
    for row in csv.reader(text.splitlines()):
        if len(row) < 3:
            continue
        try:
            out[row[0].strip().upper()] = float(row[2])
        except ValueError:
            continue
    return out


def _indexed(params, prefix):
    """{PREFIX1: v, PREFIX2: v, …} → 1..n 連續的陣列（缺號則報錯）；沒有則回傳 None。"""
    idx = {int(m.group(1)): v for k, v in params.items()
           if (m := re.fullmatch(re.escape(prefix) + r"(\d+)", k))}
    if not idx:
        return None
    n = max(idx)
    miss = [i for i in range(1, n + 1) if i not in idx]
    if miss:
        raise ValueError(f"參數 {prefix} 缺少編號 {miss}")
    return np.array([idx[i] for i in range(1, n + 1)])


@dataclass
class ChainSections:
    """AutoSection 的結果：點（已平移使 x1 = 0）與逐元素斷面。"""
    points: np.ndarray            # (n, 2) 模型座標
    A: np.ndarray                 # (n-4,) 可變形元素的面積
    I: np.ndarray                 # (n-4,) 平面內慣性矩
    c: np.ndarray | None = None   # (n-4,) 最外纖維距離（算應力用）
    x_shift: float = 0.0          # 原始 x1（模型 x = 原始 x − x_shift）

    @property
    def n_flex(self):
        """可變形元素數（= 點數 − 4）。"""
        return len(self.A)

    @classmethod
    def from_params(cls, params, c_prefix=None):
        X, Y = _indexed(params, "X"), _indexed(params, "Y")
        A, I = _indexed(params, "AREA"), _indexed(params, "SECTION")
        if X is None or Y is None or A is None or I is None:
            raise ValueError("CSV 裡找不到 X1..、Y1..、AREA1..、SECTION1..（Creo AutoSection 參數）")
        if len(X) != len(Y):
            raise ValueError(f"X 有 {len(X)} 點、Y 有 {len(Y)} 點，數量不同")
        if len(A) != len(I):
            raise ValueError(f"AREA 有 {len(A)} 個、SECTION 有 {len(I)} 個，數量不同")
        if len(X) != len(A) + 4:
            raise ValueError(f"點數 {len(X)} 應為元素數 {len(A)} + 4"
                             "（可變形鏈 n+1 點 + 轉軸、耳墊、耳墊 2）")
        if np.any(A <= 0) or np.any(I <= 0):
            bad = np.where((A <= 0) | (I <= 0))[0] + 1
            raise ValueError(f"元素 {bad.tolist()} 的 AREA 或 SECTION ≤ 0")
        c = _indexed(params, c_prefix.upper()) if c_prefix else None
        if c is not None and len(c) != len(A):
            raise ValueError(f"{c_prefix} 有 {len(c)} 個，應為 {len(A)} 個")
        return cls(np.column_stack([X - X[0], Y]), A, I, c, float(X[0]))

    @classmethod
    def from_csv(cls, path, c_prefix=None):
        return cls.from_params(read_params(path), c_prefix)

    def band(self, E, nu, **kw) -> BeamLine:
        """可變形鏈（點 1..n-3）的 BeamLine；E 可為純量或逐元素陣列。"""
        k = self.n_flex + 1
        return BeamLine.from_elements(self.points[:k], E, nu, A=self.A, I_bend=self.I,
                                      c=self.c, **kw)


# =============================================================================
# 耳罩與模型
# =============================================================================
def _rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass
class Earcup:
    pivot: np.ndarray             # 點 28（耳殼轉軸）
    pad: np.ndarray               # 點 29（施力點）
    pad2: np.ndarray              # 點 30
    locked: bool = False          # True = 鎖定轉軸（Excel 鎖定旋角）
    pad_t: float = 0.0            # 耳墊厚度 [mm]
    pad_comp: float = 0.0         # 壓縮率（0.16 = 16%）
    hc_offset: float = 0.0        # Hc 扣掉的「點 1 到頭戴底部距離」

    def __post_init__(self):
        for k in ("pivot", "pad", "pad2"):
            setattr(self, k, np.asarray(getattr(self, k), float)[:2])

    @property
    def load_point(self):
        return self.pad if self.locked else self.pivot

    @property
    def flat_angle(self):
        """free 模式：讓 29→30 垂直（方向同原本的上/下）需要的轉角 [rad]。"""
        v = self.pad2 - self.pad
        target = np.pi / 2 if v[1] >= 0 else -np.pi / 2
        a = target - np.arctan2(v[1], v[0])
        return (a + np.pi) % (2 * np.pi) - np.pi

    def transform(self, P, x_load, theta=0.0):
        """耳罩上任意點（模型座標 (n, 2) 或 (n, 3)，原始位置）→ 目前位置（剛體運動）。

        free：繞轉軸轉 flat_angle（耳墊壓平），再跟著轉軸平移；
        locked：繞耳墊點轉 theta（剛性臂轉角），再跟著耳墊點平移。前後座標 z 不變。
        """
        P = np.array(P, float)
        ref = self.load_point
        a = theta if self.locked else self.flat_angle
        P[:, :2] = (P[:, :2] - ref) @ _rot2(a).T + np.asarray(x_load, float)[:2]
        return P

    def points(self, x_load, theta=0.0):
        """耳罩三點（轉軸、耳墊、耳墊 2）的目前位置。x_load：施力點位置；theta：剛性臂轉角。"""
        return self.transform(np.array([self.pivot, self.pad, self.pad2]), x_load, theta)

    def width(self, pts):
        """頭寬（開口）= 2 × (x耳墊 + 厚度 × 壓縮率)。"""
        return 2.0 * (pts[1, 0] + self.pad_t * self.pad_comp)

    @staticmethod
    def angle(pts):
        """耳罩角度 [deg]（29→30 偏離垂直；同 Excel G40）。"""
        d = pts[2] - pts[1]
        a = np.degrees(np.arctan2(d[1], d[0])) - 90.0
        return (a + 180.0) % 360.0 - 180.0


@dataclass
class FoamPad:
    """耳墊朝向頭的那一面：一排「只受壓」的彈簧點（耳罩原始位置、模型座標 x, y）。

    k = E × 面積 / 厚度（泡棉當線彈性；E 用 LS-DYNA 常用的 0.1 MPa，或為了收斂用 10 MPa）。
    """
    points: np.ndarray      # (n, 2)
    area: np.ndarray        # (n,) mm²（投影到耳墊面）
    thickness: np.ndarray   # (n,) mm（該處泡棉厚度，沿耳墊面法向）

    def stiffness(self, E):
        return float(E) * self.area / np.maximum(self.thickness, 1e-6)

    @classmethod
    def from_surface(cls, xyz, tri, cup: "Earcup", ds=2.0, dh=0.5):
        """耳墊零件的表面三角形（模型座標）→ 接觸面上的彈簧點。

        1. 耳墊面方向 t = 29→30（單位向量），朝頭的法向 n = t 的垂直方向中 x 分量 < 0 的那個
        2. 每個三角形：形心沿 t 的座標 s、沿 n 的高度 h、面積 × |法向 · n|（投影面積）
        3. 沿 s 每 ds 一格：該格 h 的範圍 [h_min, h_max] = 泡棉厚度；h 高於中間的三角形 = 朝頭的面
           （|法向 · n| < 0.5 的側面不算）
        4. 同一格再依 h 每 dh 合併成一個彈簧點（位置 = 面積加權形心）
        """
        xyz, tri = np.asarray(xyz, float), np.asarray(tri, int)
        t = cup.pad2 - cup.pad
        t = t / np.linalg.norm(t)
        n = np.array([-t[1], t[0]])
        if n[0] > 0:
            n = -n
        v = xyz[tri]
        c = v.mean(axis=1)
        cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        A = 0.5 * np.linalg.norm(cr, axis=1)
        cosn = np.abs(cr[:, :2] @ n) / np.maximum(2 * A, 1e-30)
        s_, h_ = c[:, :2] @ t, c[:, :2] @ n
        ib = np.floor((s_ - s_.min()) / ds).astype(int)
        pts, area, thick = [], [], []
        for b in np.unique(ib):
            m = ib == b
            hmin, hmax = h_[m].min(), h_[m].max()
            if hmax - hmin < 1e-6:
                continue
            front = m & (h_ > 0.5 * (hmin + hmax)) & (cosn > 0.5)
            if not front.any():
                continue
            ih = np.floor((hmax - h_[front]) / dh).astype(int)
            for j in np.unique(ih):
                sel = np.where(front)[0][ih == j]
                w = A[sel] * cosn[sel]
                pts.append((c[sel, :2] * w[:, None]).sum(0) / w.sum())
                area.append(w.sum())
                thick.append(hmax - hmin)
        if not pts:
            raise ValueError("耳墊零件上找不到朝向頭的面（請確認選的是耳墊、點 29→30 的方向）")
        return cls(np.array(pts), np.array(area), np.array(thick))

    def save(self, path):
        np.savez_compressed(path, points=self.points, area=self.area, thickness=self.thickness)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["points"], d["area"], d["thickness"])


@dataclass
class ChainResult(QuickResult):
    width: np.ndarray = None        # 頭寬（開口）
    hc: np.ndarray = None
    cup_angle: np.ndarray = None    # [deg]
    cup: list = field(default_factory=list)   # 每步耳罩三點 (3, 2)
    pad_force: list = field(default_factory=list)   # 耳墊接觸時：每步各彈簧點的力 [N]
    pad_points: list = field(default_factory=list)  # 每步各彈簧點目前位置 (n, 2)

    @property
    def pressure_center(self):
        """耳墊接觸時：每步壓力中心沿耳墊面的位置（0 = 下緣、1 = 上緣；沒有接觸為 nan）。"""
        out = []
        for F, P in zip(self.pad_force, self.pad_points):
            if F.sum() <= 0:
                out.append(np.nan)
                continue
            y = P[:, 1]
            out.append(((F * y).sum() / F.sum() - y.min()) / max(np.ptp(y), 1e-12))
        return np.array(out)

    def table(self):
        pc = self.pressure_center if self.pad_force else None
        head = "頭寬[mm]  撐開/側[mm]  夾持力[N]  夾持力[gf]  Hc[mm]  耳罩角度[deg]  最大應力[MPa]"
        lines = [head + ("  壓力中心(0下緣/1上緣)" if pc is not None else "")]
        for i in range(len(self.spread)):
            lines.append(f"{self.width[i]:8.2f} {self.spread[i]:11.2f} {self.force[i]:10.3f} "
                         f"{self.force_gf[i]:10.1f} {self.hc[i]:7.2f} {self.cup_angle[i]:13.2f} "
                         f"{self.band_stress[i]:13.1f}" + (f" {pc[i]:12.2f}" if pc is not None else ""))
        return "\n".join(lines)

    def to_csv(self, path):
        cols = ["width", "spread", "force_N", "force_gf", "hc", "cup_angle_deg", "load_dy",
                "band_stress"]
        vals = [self.width, self.spread, self.force, self.force_gf, self.hc, self.cup_angle,
                self.hinge_dy, self.band_stress]
        if self.pad_force:
            cols.append("pressure_center")
            vals.append(self.pressure_center)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in np.column_stack(vals):
                w.writerow([f"{v:.6g}" for v in row])


@dataclass
class ChainClamp:
    band: BeamLine                # 可變形鏈（點 1..27）
    cup: Earcup
    rigid_factor: float = 1e3
    pad: FoamPad | None = None    # 耳墊接觸面（鎖定轉軸時改用平板壓耳墊彈簧）
    foam_E: float = 0.0           # 泡棉 E [MPa]；0 = 不用耳墊接觸（同 Excel：力加在點 29）

    @property
    def contact_mode(self):
        return self.cup.locked and self.pad is not None and self.foam_E > 0

    def quick(self) -> QuickClamp:
        """等效的 QuickClamp：鏈末端 → 施力點為剛性臂（free：轉軸 28；locked：耳墊 29）。"""
        return QuickClamp(self.band, self.cup.load_point, rigid_factor=self.rigid_factor)

    @property
    def width0(self):
        if self.contact_mode:                        # 平板剛好碰到耳墊最內側的點
            return 2.0 * self.pad.points[:, 0].min()
        return self.cup.width(self.cup.points(self.cup.load_point))

    def spread_for_width(self, width):
        """頭寬 → 施力點的 X 位移（兩種模式下耳墊 x 都 = 施力點 x + 常數）。"""
        return (width - self.width0) / 2.0

    def run(self, width, n_steps=20, verbose=False, **kw) -> ChainResult:
        """撐開到頭寬 width（mm），分 n_steps 步。

        一般：施力點（轉軸 / 耳墊點 29）給定 X 位移。
        耳墊接觸（contact_mode）：耳墊彈簧點剛性連在耳墊點 29 上，平板從剛好碰到最內側的點
        移到 x = width/2；每次疊代依目前位置判斷哪些點被壓到（PlaneContact），
        夾持力 = 彈簧力合計，頭寬 = 2 × 平板位置（同 LS-DYNA 的兩片平板距離）。
        """
        q = self.quick()
        contact = None
        if self.contact_mode:
            from .contact import RigidPadContact

            x0 = self.pad.points[:, 0].min()
            if width / 2 <= x0:
                raise ValueError(f"目標頭寬必須大於初始頭寬 {2 * x0:.1f} mm")
            k = self.pad.stiffness(self.foam_E)
            contact = lambda info: RigidPadContact(info["hinge"], self.pad.points,  # noqa: E731
                                                   self.cup.load_point, [x0, 0, 0],
                                                   [width / 2, 0, 0], [1, 0, 0], k, "pad",
                                                   smooth=np.minimum(0.01, 1e-4 / k))
            kw.setdefault("max_cuts", 12)
        r = q.run(self.spread_for_width(width), n_steps=n_steps, verbose=verbose, contact=contact,
                  **kw)
        pad_f, pad_p = [], []
        if contact is not None:
            pad_f.append(np.zeros(len(self.pad.points)))
            pad_p.append(self.pad.points.copy())
            for k_, st in enumerate(q.last_steps, 1):
                pad_f.append(st.contact_forces[0][:, 0].copy())
                band, _f, arm = r.shapes[k_]
                pad_p.append(self.cup.transform(self.pad.points, arm[1, :2], r.hinge_rot[k_])[:, :2])
        lam = np.r_[0.0, [st.lam for st in q.last_steps]]
        cups, W, hc, ang = [], [], [], []
        for k, (band, _frame, arm) in enumerate(r.shapes):
            theta = r.hinge_rot[k]
            pts = self.cup.points(arm[1, :2], theta)
            cups.append(pts)
            if contact is not None:
                W.append(self.width0 + lam[k] * (width - self.width0))
            else:
                W.append(self.cup.width(pts))
            ymax = max(band[:, 1].max(), pts[:, 1].max())
            hc.append(ymax - pts[1, 1] - self.cup.hc_offset)
            ang.append(self.cup.angle(pts))
        W = np.array(W)
        return ChainResult(r.spread, W, r.force, r.hinge_dy, r.hinge_rot, r.band_stress,
                           r.frame_stress, r.frame_axial, r.shapes, r.band_rot,
                           width=W, hc=np.array(hc), cup_angle=np.array(ang), cup=cups,
                           pad_force=pad_f, pad_points=pad_p)


def chain_from_sections(sec: ChainSections, E, nu, *, locked=False, pad_t=0.0, pad_comp=0.0,
                        hc_offset=0.0, yield_strength=None, curl_C=0.0, rigid_factor=1e3):
    """AutoSection → ChainClamp。E：純量或長度 = 可變形元素數的陣列。"""
    E = np.asarray(E, float)
    if E.ndim and len(E) != sec.n_flex:
        raise ValueError(f"E 有 {len(E)} 個值，應為 1 個或 {sec.n_flex} 個（每個可變形元素一個）")
    band = sec.band(E, nu, yield_strength=yield_strength, curl_C=curl_C)
    P = sec.points
    cup = Earcup(P[-3], P[-2], P[-1], locked=locked, pad_t=pad_t, pad_comp=pad_comp,
                 hc_offset=hc_offset)
    return ChainClamp(band, cup, rigid_factor)


# =============================================================================
# 輸入檔（TOML）與命令列
# =============================================================================
def load_chain_case(path):
    """讀 TOML，回傳 (ChainClamp, 目標頭寬, 步數)。

    [chain]
    sections = "hdt863.csv"     # Creo AutoSection 參數 CSV（相對於 TOML）
    E = 2400                    # 或逐元素 [..]（可變形元素數個）
    nu = 0.38
    yield = 60                  # 可省略
    curl_C = 0.0                # 實體校正（fem3d.prepare）
    c_prefix = "C"              # 可省略：應力用最外纖維距離的參數名稱前綴
    [earcup]
    mode = "free"               # 或 "locked"
    pad_thickness = 15
    pad_compression = 16        # %
    hc_offset = 0
    pad = "chain_pad.npz"       # 可省略：耳墊朝頭的面（鎖定轉軸時平板壓耳墊彈簧）
    foam_E = 0.1                # 泡棉 E [MPa]；0 = 力加在點 29（同 Excel）
    [load]
    target_width = 150
    steps = 20
    """
    import tomllib

    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    ch, cp, ld = cfg["chain"], cfg.get("earcup", {}), cfg["load"]
    sec = ChainSections.from_csv(path.parent / ch["sections"], ch.get("c_prefix"))
    mode = cp.get("mode", "free")
    if mode not in ("free", "locked"):
        raise ValueError(f"[earcup] mode 應為 free 或 locked，不是 {mode!r}")
    q = chain_from_sections(sec, ch["E"], ch["nu"], locked=mode == "locked",
                            pad_t=cp.get("pad_thickness", 0.0),
                            pad_comp=cp.get("pad_compression", 0.0) / 100.0,
                            hc_offset=cp.get("hc_offset", 0.0), yield_strength=ch.get("yield"),
                            curl_C=ch.get("curl_C", 0.0),
                            rigid_factor=cfg.get("solver", {}).get("rigid_factor", 1e3))
    if cp.get("pad") and (path.parent / cp["pad"]).exists():
        q.pad = FoamPad.load(path.parent / cp["pad"])
        q.foam_E = float(cp.get("foam_E", 0.1))
    return q, float(ld["target_width"]), int(ld.get("steps", 20))


def main(argv=None):
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("用法：python -m fem3d.chain 輸入檔.toml")
        return 1
    path = Path(argv[0])
    q, width, steps = load_chain_case(path)
    if q.contact_mode:
        print(f"耳墊接觸：{len(q.pad.points)} 個彈簧點，泡棉 E = {q.foam_E:g} MPa（頭寬 = 兩片平板距離）")
    print(f"耳罩：{'鎖定轉軸' if q.cup.locked else '轉軸可轉'}；初始頭寬 {q.width0:.2f} mm → "
          f"目標 {width:.2f} mm，{steps} 步")
    res = q.run(width, n_steps=steps)
    print(res.table())
    ys = q.band.yield_strength
    if ys and np.nanmax(res.band_stress) > ys:
        print(f"警告：最大應力 {np.nanmax(res.band_stress):.1f} MPa 超過降伏 {ys} MPa")
    stem = path.with_suffix("")
    res.to_csv(f"{stem}_result.csv")
    print(f"輸出：{stem}_result.csv；最後一步 {res.force[-1]:.3f} N = {res.force[-1] / GF:.1f} gf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
