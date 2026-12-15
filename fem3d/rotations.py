"""3D 旋轉工具（大變形分析用）。

大變形時節點的轉角不能再當成向量直接相加（先繞 x 轉 90° 再繞 y 轉 90°，
和反過來的順序結果不同），所以每個節點存一個 3×3 旋轉矩陣 R，更新時用矩陣相乘：

    R_new = exp(Δθ) · R_old

exp：旋轉向量 θ（方向 = 轉軸，長度 = 角度）→ 旋轉矩陣（Rodrigues 公式）
log：旋轉矩陣 → 旋轉向量（exp 的反運算）

所有函式都可以一次處理很多個（輸入的最後一或兩軸為 3 或 3×3）。
"""
import numpy as np


def skew(v):
    """向量 → 反對稱矩陣，skew(a) @ b = a × b。"""
    v = np.asarray(v, float)
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def exp_so3(theta):
    """Rodrigues：R = I + (sin t / t) K + ((1 - cos t) / t²) K²，K = skew(θ)，t = |θ|。"""
    theta = np.asarray(theta, float)
    t = np.linalg.norm(theta, axis=-1)[..., None, None]
    K = skew(theta)
    small = t < 1e-6
    ts = np.where(small, 1.0, t)
    a = np.where(small, 1 - t**2 / 6, np.sin(ts) / ts)
    b = np.where(small, 0.5 - t**2 / 24, (1 - np.cos(ts)) / ts**2)
    return np.eye(3) + a * K + b * (K @ K)


def log_so3(R):
    """旋轉矩陣 → 旋轉向量（角度需小於 π；梁元素內的局部轉角遠小於此）。"""
    R = np.asarray(R, float)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    t = np.arccos(c)
    v = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2],
                        R[..., 0, 2] - R[..., 2, 0],
                        R[..., 1, 0] - R[..., 0, 1]], axis=-1)
    small = t < 1e-6
    ts = np.where(small, 1.0, t)
    f = np.where(small, 1 + t**2 / 6, ts / np.sin(ts))
    return v * f[..., None]
