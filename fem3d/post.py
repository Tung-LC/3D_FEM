"""後處理：畫圖、輸出 ParaView 檔案。"""
import numpy as np


def plot_frame(model, group, scale=1.0, ax=None, title=None):
    """畫梁模型變形前（灰）後（紅）。對應 MATLAB 版的 figure(1) 畫圖段落。"""
    import matplotlib.pyplot as plt

    if ax is None:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")
    X = model.nodes
    U = model.nodal()[:, :3]
    Xd = X + scale * U
    for i, j in group.conn:
        ax.plot(*X[[i, j]].T, color="0.6", lw=1)
        ax.plot(*Xd[[i, j]].T, color="tab:red", lw=2)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    allp = np.vstack([X, Xd])
    span = (allp.max(0) - allp.min(0)).max() / 2
    mid = (allp.max(0) + allp.min(0)) / 2
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    ax.set_title(title or f"grey: undeformed, red: deformed (x{scale:g})")
    return ax


_VTK_CELL = {4: "tetra", 10: "tetra10", 8: "hexahedron", 2: "line"}


def write_vtu(path, model, group, cell_data=None):
    """輸出 .vtu，可用 ParaView 開啟（Warp By Vector 看變形，顏色看應力）。"""
    import meshio

    U = model.nodal()[:, :3]
    nen = group.conn.shape[1]
    cd = {k: [np.asarray(v)] for k, v in (cell_data or {}).items()}
    meshio.write(path, meshio.Mesh(model.nodes, [(_VTK_CELL[nen], group.conn)],
                                   point_data={"displacement": U}, cell_data=cd))
