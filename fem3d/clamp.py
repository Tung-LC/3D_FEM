"""夾持力模擬：頭戴 + 轉軸 + 耳罩 + 平行平板接觸。

=============================================================================
模型組成（以右耳為例，左耳為 x 鏡射）
=============================================================================

    頭戴中心線（共旋轉梁，來自 CSV）
        │  端點
        │  剛性連桿
      [轉軸 1]  點 p1、軸向 a1，可設定「允許轉動 / 鎖住」
        │  剛性連桿（支架 yoke）
      [轉軸 2]  點 p2、軸向 a2，同上（可省略）
        │  剛性連桿
      耳罩中心 C ── 剛性輻條 ── 耳罩邊緣 n 個點（橢圓，長短半軸 a、b）
                                  │
                         平行平板（剛體，接觸）

剛體：用勁度很大（頭戴最大勁度 × rigid_factor）的梁元素代替，不需要另外寫剛體公式。

轉軸：一段很短（hinge_len）沿軸向 a 的梁。梁的「扭轉」剛好就是繞 a 轉動，所以
    鎖住：扭轉勁度 = 剛體勁度
    允許轉動：扭轉勁度 = 0（完全不傳遞繞 a 的力矩）
    其餘方向（拉壓、彎曲）都是剛體 → 兩邊只能繞 a 相對轉動。

    允許轉動的轉軸在耳罩還沒貼平前是一個「機構」（可以自由轉），整體矩陣會奇異。
    處理方式：只在切線矩陣加一個繞 a 的小彈簧（_HingeStabilizer），不加進內力。
    Newton 的答案由「殘差 = 0」決定，這個彈簧不產生力，所以不影響答案；
    耳罩貼上平板後，接觸提供的轉動勁度遠大於它，收斂速度也不受影響。

平板：x = ±(W/2 − t·c)，W 為頭寬（開口寬度），t 為泡棉厚度，c 為壓縮率。
    耳罩接觸面 = CAD 上泡棉表面（未壓縮）；泡棉壓縮 t·c 等同平板往內移 t·c，
    和 Excel 的「開口距離 = 節點距離 + 泡棉厚度 × 壓縮率」一致。
    加載：平板從「剛好碰到耳罩」的位置，分 n 步移到目標位置。

結果：
    夾持力 = 該側平板的接觸力總和
    耳罩傾角 = 耳罩法向量與平板法向量的夾角（轉軸可轉時應 ≈ 0，代表貼平）
    轉軸角度 = 轉軸兩側的相對轉角
=============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .contact import PlaneContact
from .core import Model
from .elements import FrameGroup
from .headband import centerline_frame_model
from .nonlinear import solve_nonlinear
from .rotations import log_so3


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _mirror_point(p):
    p = np.array(p, float)
    p[0] = -p[0]
    return p


@dataclass
class Hinge:
    point: tuple            # 轉軸位置 (x, y, z)
    axis: tuple             # 轉軸方向
    locked: bool = False    # True = 鎖住（不能轉）

    def mirrored(self):
        return Hinge(_mirror_point(self.point), _mirror_point(self.axis), self.locked)


@dataclass
class Earcup:
    """一個耳罩的幾何（單位 mm）。座標皆為 CAD 中自由狀態（未戴上）的位置。"""
    pad_center: tuple                  # 耳罩接觸面（泡棉表面）中心
    pad_normal: tuple                  # 接觸面法向量，指向頭（右耳約為 (-1, 0, 0)）
    pad_major_dir: tuple = (0, 0, 1)   # 橢圓長軸方向（會自動投影到接觸面內）
    pad_a: float = 30.0                # 長半軸
    pad_b: float = 25.0                # 短半軸
    n_points: int = 16                 # 邊緣接觸點數
    hinges: list = field(default_factory=list)   # 由頭戴端往耳罩方向依序的 Hinge
    foam_thickness: float = 0.0
    foam_compression: float = 0.0      # 0.16 = 16%

    def mirrored(self):
        return replace(self,
                       pad_center=_mirror_point(self.pad_center),
                       pad_normal=_mirror_point(self.pad_normal),
                       pad_major_dir=_mirror_point(self.pad_major_dir),
                       hinges=[h.mirrored() for h in self.hinges])


@dataclass
class _Side:
    name: str
    earcup: Earcup
    center: int = -1
    rim: list = field(default_factory=list)
    hinge_nodes: list = field(default_factory=list)   # [(Ha, Hb, axis0)]
    contact: PlaneContact = None


@dataclass
class ClampResult:
    head_width: float
    sides: dict           # name → dict(force, tilt_deg, hinge_deg, active_points, ...)
    curve: np.ndarray     # 每一步 [平板半寬, 各側夾持力（順序同 names）]
    names: list
    nonlinear: object


class _HingeStabilizer:
    """自由轉軸的穩定彈簧：只在切線矩陣加 k · [a aᵀ, −a aᵀ; −a aᵀ, a aᵀ]（兩端轉角自由度），沒有力。"""

    def __init__(self, Ha, Hb, axis0, k):
        self.Ha, self.Hb, self.axis0, self.k = Ha, Hb, np.asarray(axis0, float), k

    def tangent(self, x, R, model):
        a = R[self.Ha] @ self.axis0                       # 轉軸目前的方向
        kaa = self.k * np.outer(a, a)
        ia = model.dof(self.Ha, 3) + np.arange(3)
        ib = model.dof(self.Hb, 3) + np.arange(3)
        idx = np.concatenate([ia, ib])
        Kl = np.block([[kaa, -kaa], [-kaa, kaa]])
        return np.repeat(idx, 6), np.tile(idx, 6), Kl.ravel()


def _ref_for(d):
    """剛性連桿的 ref：取和連桿方向最不平行的座標軸。"""
    return np.eye(3)[np.argmin(np.abs(_unit(d)))]


class ClampModel:
    """建立並求解夾持力模型。

    points, b, h, E, nu ：頭戴中心線與斷面（同 centerline_frame_model）
    right               ：右耳 Earcup（中心線最後一點接右耳）
    left                ：左耳 Earcup；None 時自動用右耳的 x 鏡射；
                          half=True 時不建左耳（半邊模型，如 Excel）
    fixed_node          ：完全固定的節點（預設：中心線上最高的點，即頭頂）
    """

    def __init__(self, points, b, h, E, nu, right: Earcup, left: Earcup | None = None,
                 half=False, fixed_node=None, ref=(0, 1, 0),
                 rigid_factor=1e2, hinge_len=1.0, k_pen=1000.0,
                 band=None):
        points = np.asarray(points, float)
        if band is None:
            _, band = centerline_frame_model(points, b, h, E, nu, ref)
        self.band = band
        self.n_band = len(points)
        self.k_pen = k_pen

        self.stabilizers = []
        # 穩定彈簧：取頭戴元素平均彎曲勁度 EI/L 的 1%（只影響收斂速度）
        stab_k = 0.01 * np.mean(band.EIy / np.linalg.norm(np.diff(points, axis=0), axis=1))
        EA_r = rigid_factor * band.EA.max()
        EI_r = rigid_factor * max(band.EIy.max(), band.EIz.max())
        GJ_r = rigid_factor * max(band.GJ.max(), band.EIy.max())

        nodes = [p for p in points]
        rigid = []          # (i, j)
        hinges = []         # (i, j, GJ)

        def add(p):
            nodes.append(np.asarray(p, float))
            return len(nodes) - 1

        def link(i, j):
            if np.linalg.norm(nodes[i] - nodes[j]) > 1e-9:
                rigid.append((i, j))
                return True
            return False

        sides = [_Side("right", right)]
        if not half:
            sides.insert(0, _Side("left", left if left is not None else right.mirrored()))
        ends = {"right": self.n_band - 1, "left": 0}

        for s in sides:
            ec = s.earcup
            cur = ends[s.name]
            for hg in ec.hinges:
                a = _unit(hg.axis)
                p = np.asarray(hg.point, float)
                ends_h = [p - 0.5 * hinge_len * a, p + 0.5 * hinge_len * a]
                near = int(np.argmin([np.linalg.norm(q - nodes[cur]) for q in ends_h]))
                Ha, Hb = add(ends_h[near]), add(ends_h[1 - near])
                if not link(cur, Ha):
                    raise ValueError(f"{s.name} 轉軸位置與前一個節點重合，請檢查座標")
                GJ = GJ_r if hg.locked else 0.0
                hinges.append((Ha, Hb, GJ))
                s.hinge_nodes.append((Ha, Hb, a))
                if not hg.locked:
                    self.stabilizers.append(_HingeStabilizer(Ha, Hb, a, stab_k))
                cur = Hb
            n = _unit(ec.pad_normal)
            u = np.asarray(ec.pad_major_dir, float)
            u = _unit(u - (u @ n) * n)
            v = np.cross(n, u)
            if np.linalg.norm(np.asarray(ec.pad_center, float) - nodes[cur]) > 1e-9:
                C = add(ec.pad_center)
                link(cur, C)
            else:
                C = cur                                   # 耳罩中心就在前一個節點上
            s.center = C
            s.normal0 = n
            for phi in np.linspace(0, 2 * np.pi, ec.n_points, endpoint=False):
                r = add(np.asarray(ec.pad_center) + ec.pad_a * np.cos(phi) * u + ec.pad_b * np.sin(phi) * v)
                rigid.append((C, r))
                s.rim.append(r)

        nodes = np.array(nodes)
        self.model = Model(nodes, 6)
        self.model.add_group(band)
        if rigid:
            rc = np.array(rigid)
            refs = [_ref_for(nodes[j] - nodes[i]) for i, j in rigid]
            self.model.add_group(FrameGroup(rc, EA_r, GJ_r, EI_r, EI_r, ref=refs))
        if hinges:
            hc = np.array([(i, j) for i, j, _ in hinges])
            refs = [_ref_for(nodes[j] - nodes[i]) for i, j, _ in hinges]
            self.model.add_group(FrameGroup(hc, EA_r, [g for _, _, g in hinges], EI_r, EI_r, ref=refs))

        if fixed_node is None:
            fixed_node = int(np.argmax(points[:, 2]))
        self.model.fix(fixed_node, range(6))
        self.sides = sides
        self.fixed_node = fixed_node

    # ------------------------------------------------------------------
    def solve(self, head_width, n_steps=20, verbose=False, **kw):
        """平板撐開到頭寬 head_width（全寬，mm），回傳 ClampResult。"""
        X = self.model.nodes
        contacts = []
        for s in self.sides:
            ec = s.earcup
            sign = 1.0 if s.name == "right" else -1.0
            # 平板（頭的側面）在兩個耳罩之間，把耳罩往外推：
            # 右側平板法向量 +x（耳罩只能在平板外側），左側 −x
            plate_n = np.array([sign, 0.0, 0.0])
            target = sign * (head_width / 2 - ec.foam_thickness * ec.foam_compression)
            start = sign * min(sign * X[s.rim, 0])               # 最內側的耳罩點剛好碰到
            if sign * target < sign * start - 1e-9:
                raise ValueError(f"{s.name}：頭寬小於自由狀態的耳罩間距，沒有夾持力")
            s.contact = PlaneContact(s.rim, [start, 0, 0], [target, 0, 0], plate_n, self.k_pen, s.name)
            contacts.append(s.contact)

        res = solve_nonlinear(self.model, n_steps=n_steps, contacts=contacts,
                              stabilizers=self.stabilizers, verbose=verbose, **kw)
        x, R = res.x, res.R

        out = {}
        for s, c in zip(self.sides, contacts):
            F = c.forces(x, 1.0)
            Fn = F @ c.n                                        # 平板把耳罩往外推的力（正值）
            n_now = R[s.center] @ s.normal0
            tilt = np.degrees(np.arccos(np.clip(-(n_now @ c.n), -1, 1)))  # 耳罩法向量應與平板法向量相反
            hinge_deg = []
            for Ha, Hb, a0 in s.hinge_nodes:
                rel = log_so3(R[Hb] @ R[Ha].T)
                hinge_deg.append(float(np.degrees(rel @ (R[Ha] @ a0))))
            active = np.where(Fn > 0)[0]
            cop = (Fn @ x[s.rim]) / Fn.sum() if Fn.sum() > 0 else None   # 壓力中心
            out[s.name] = dict(force=float(Fn.sum()),
                               tilt_deg=float(tilt),
                               hinge_deg=hinge_deg,
                               active_points=active.tolist(),
                               n_points=len(s.rim),
                               center_of_pressure=cop,
                               pad_center=x[s.center],
                               penetration=float(max(0.0, -c.gaps(x, 1.0).min())))

        rows = []
        for st in res.steps:
            r = [abs(contacts[-1].plane_point(st.lam)[0])]
            for cf, c in zip(st.contact_forces, contacts):
                r.append(float((cf @ c.n).sum()))
            rows.append(r)
        return ClampResult(head_width, out, np.array(rows), [s.name for s in self.sides], res)
