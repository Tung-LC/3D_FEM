"""頭戴夾持力快速評估：視窗介面。

    python clamp_gui.py          （或雙擊 start_gui.bat；打包見 build_exe.bat）

分頁 1「建立案例」（每個設計一次，約 1 分鐘）
    選 STEP → 自動判斷座標（上方向、對稱面）→ 側視圖 → 點選或輸入耳罩轉軸（CAD 座標）
    → 材料 → 「校正」：fem3d.prepare（抽斷面、線性 Tet10 校正 C）→ 案例資料夾（TOML + CSV + 外表面）
分頁 2「夾持力」（日常使用，幾秒）
    開啟案例 → 可改 E、σy、目標開口 → 「計算」：fem3d.quick
    → 夾持力–開口曲線、變形後的樣子（拉桿選撐開量）、3D 實體、匯出 CSV / PNG / STL、多案例比較

座標：介面上輸入、顯示的都是 CAD 座標；內部換成模型座標（X 左右、Y 上、Z 前後，fem3d.cadframe）。
計算在背景執行緒執行（視窗不會卡住），輸出訊息顯示在下方記錄區。
設定存在 %APPDATA%\\clamp3d_gui.json（Windows）或 ~/.clamp3d_gui.json。
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import queue
import sys
import threading
import tomllib
import traceback
import warnings
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fem3d.cadframe import CadFrame, detect_frame  # noqa: E402
from fem3d.quick import GF, load_case  # noqa: E402
from fem3d.surface import SurfaceMap, load_surface, mirror, write_stl  # noqa: E402

APP_VERSION = "0.1.0"
APP_NAME = "頭戴夾持力快速評估"

matplotlib.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC",
                                          "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.size"] = 8
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


# =============================================================================
# 設定檔、背景執行
# =============================================================================
def _settings_path():
    base = os.environ.get("APPDATA")
    return Path(base) / "clamp3d_gui.json" if base else Path.home() / ".clamp3d_gui.json"


def load_settings():
    try:
        return json.loads(_settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(d):
    try:
        _settings_path().write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


class _QueueWriter(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(("log", s))
        return len(s)


class Worker:
    """一次只跑一個背景工作；輸出、結果經由 queue 交回主執行緒（Tk 只能在主執行緒操作）。"""

    def __init__(self, root, log):
        self.root, self.log = root, log
        self.q = queue.Queue()
        self.busy = False
        root.after(100, self._poll)

    def run(self, fn, on_done, on_error=None):
        if self.busy:
            messagebox.showinfo(APP_NAME, "上一個工作還在執行，請稍候")
            return
        self.busy = True

        def target():
            w = _QueueWriter(self.q)
            try:
                with contextlib.redirect_stdout(w), contextlib.redirect_stderr(w), \
                        warnings.catch_warnings():
                    warnings.simplefilter("always")
                    warnings.showwarning = lambda m, *a, **k: w.write(f"注意：{m}\n")
                    res = fn()
                self.q.put(("done", (on_done, res)))
            except Exception as e:                    # noqa: BLE001 —— 全部交給介面顯示
                self.q.put(("error", (on_error, e, traceback.format_exc())))

        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log(val)
                elif kind == "done":
                    self.busy = False
                    val[0](val[1])
                else:
                    self.busy = False
                    cb, e, tb = val
                    if cb is not None and cb(e):
                        continue
                    self.log(tb)
                    messagebox.showerror(APP_NAME, str(e))
        except queue.Empty:
            pass
        self.root.after(100, self._poll)


def scrollable(parent, width=300):
    """左側欄：螢幕不夠高（筆電、放大 125～150%）時可以捲動。回傳放內容的 Frame。"""
    outer = ttk.Frame(parent)
    outer.pack(side="left", fill="y")
    cv = tk.Canvas(outer, width=width, highlightthickness=0)
    sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
    inner = ttk.Frame(cv, padding=6)
    inner.bind("<Configure>", lambda e: (cv.configure(scrollregion=cv.bbox("all")),
                                         cv.configure(width=inner.winfo_reqwidth())))
    cv.create_window((0, 0), window=inner, anchor="nw")
    cv.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    cv.pack(side="left", fill="y")

    def wheel(ev):
        if inner.winfo_reqheight() > cv.winfo_height():
            cv.yview_scroll(int(-ev.delta / 120) if ev.delta else (1 if ev.num == 5 else -1), "units")

    for w in (cv, inner):
        w.bind("<Enter>", lambda e: (cv.bind_all("<MouseWheel>", wheel), cv.bind_all("<Button-4>", wheel),
                                     cv.bind_all("<Button-5>", wheel)))
        w.bind("<Leave>", lambda e: (cv.unbind_all("<MouseWheel>"), cv.unbind_all("<Button-4>"),
                                     cv.unbind_all("<Button-5>")))
    return inner


def _float(s, name, required=True):
    s = str(s).strip()
    if not s:
        if required:
            raise ValueError(f"請輸入「{name}」")
        return None
    try:
        return float(s)
    except ValueError:
        raise ValueError(f"「{name}」不是數字：{s}") from None


# =============================================================================
# 主視窗
# =============================================================================
class App:
    def __init__(self, root):
        self.root = root
        root.title(f"{APP_NAME}  v{APP_VERSION}")
        root.geometry("1280x820")
        self.cfg = load_settings()
        self.logbox = tk.Text(root, height=8, font=("Consolas", 9))
        self.logbox.pack(fill="x", side="bottom")         # 先放下方記錄區，才不會被擠掉
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        self.tab1 = ttk.Frame(nb)
        self.tab2 = ttk.Frame(nb)
        nb.add(self.tab1, text="1. 建立案例（每個設計一次）")
        nb.add(self.tab2, text="2. 夾持力")
        self.worker = Worker(root, self.log)
        self._build_tab1()
        self._build_tab2()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------
    def log(self, s):
        self.logbox.insert("end", s if s.endswith("\n") else s + "\n")
        self.logbox.see("end")

    def on_close(self):
        self._store_settings()
        save_settings(self.cfg)
        self.root.destroy()

    def _store_settings(self):
        for k, v in self.v1.items():
            self.cfg["t1_" + k] = v.get()
        self.cfg["t2_case"] = self.v2["case"].get()

    @staticmethod
    def _row(parent, r, label, var, width=12, unit=""):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=4, pady=2)
        e = ttk.Entry(parent, textvariable=var, width=width)
        e.grid(row=r, column=1, sticky="w", padx=4, pady=2)
        if unit:
            ttk.Label(parent, text=unit).grid(row=r, column=2, sticky="w")
        return e

    # ==================================================================
    # 分頁 1：建立案例
    # ==================================================================
    def _build_tab1(self):
        c = self.cfg
        keys = dict(step="", up="z", x0="", E="1500", nu="0.4", yld="", hx="", hu="",
                    size="1.5", rx="", ru="", outdir="", name="headband")
        self.v1 = {k: tk.StringVar(value=c.get("t1_" + k, d)) for k, d in keys.items()}
        for k in ("hx", "hu", "rx", "ru", "x0"):        # 換了模型不沿用
            self.v1[k].set("")
        self.frame1 = None
        self.preview = None
        self.pick = None

        left = scrollable(self.tab1)
        right = ttk.Frame(self.tab1)
        right.pack(side="left", fill="both", expand=True)

        f = ttk.LabelFrame(left, text="頭戴 STEP", padding=4)
        f.pack(fill="x", pady=3)
        ttk.Entry(f, textvariable=self.v1["step"], width=34).grid(row=0, column=0, columnspan=2)
        ttk.Button(f, text="選擇…", command=self.choose_step).grid(row=0, column=2, padx=3)
        ttk.Label(f, text="頭戴本體即可（完整或右半邊）；\n有破面時會列出位置並標在圖上",
                  foreground="gray").grid(row=1, column=0, columnspan=3, sticky="w")

        f = ttk.LabelFrame(left, text="座標（自動判斷，可修改）", padding=4)
        f.pack(fill="x", pady=3)
        ttk.Label(f, text="上方向").grid(row=0, column=0, sticky="w", padx=4)
        cb = ttk.Combobox(f, textvariable=self.v1["up"], values=["y", "z"], width=4, state="readonly")
        cb.grid(row=0, column=1, sticky="w", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._frame_changed())
        e = self._row(f, 1, "對稱面 X", self.v1["x0"], 10, "mm")
        e.bind("<FocusOut>", lambda ev: self._frame_changed())
        self.lbl_model = ttk.Label(f, text="", foreground="gray")
        self.lbl_model.grid(row=2, column=0, columnspan=3, sticky="w")

        f = ttk.LabelFrame(left, text="材料", padding=4)
        f.pack(fill="x", pady=3)
        self._row(f, 0, "楊氏係數 E", self.v1["E"], 10, "MPa")
        self._row(f, 1, "蒲松比 ν", self.v1["nu"], 10)
        self._row(f, 2, "降伏強度 σy", self.v1["yld"], 10, "MPa（可空白）")

        f = ttk.LabelFrame(left, text="耳罩轉軸（CAD 座標）", padding=4)
        f.pack(fill="x", pady=3)
        self._row(f, 0, "X", self.v1["hx"], 10, "mm")
        self.lbl_hu = ttk.Label(f, text="Z")
        self.lbl_hu.grid(row=1, column=0, sticky="w", padx=4)
        ttk.Entry(f, textvariable=self.v1["hu"], width=12).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(f, text="mm").grid(row=1, column=2, sticky="w")
        ttk.Button(f, text="在圖上點選", command=lambda: self.start_pick("hinge")).grid(
            row=2, column=0, columnspan=3, sticky="w", padx=4, pady=2)

        f = ttk.LabelFrame(left, text="進階（一般不用改）", padding=4)
        f.pack(fill="x", pady=3)
        self._row(f, 0, "網格尺寸", self.v1["size"], 8, "mm（≤ 最薄處厚度）")
        ttk.Label(f, text="剛體區起點（空白 = 頭戴末端）").grid(row=1, column=0, columnspan=3, sticky="w",
                                                         padx=4)
        self._row(f, 2, "X", self.v1["rx"], 10, "mm")
        self.lbl_ru = ttk.Label(f, text="Z")
        self.lbl_ru.grid(row=3, column=0, sticky="w", padx=4)
        ttk.Entry(f, textvariable=self.v1["ru"], width=12).grid(row=3, column=1, sticky="w", padx=4)
        ttk.Button(f, text="在圖上點選", command=lambda: self.start_pick("rigid")).grid(
            row=4, column=0, sticky="w", padx=4)
        ttk.Button(f, text="清除", command=self.clear_rigid).grid(row=4, column=1, sticky="w")

        f = ttk.LabelFrame(left, text="輸出", padding=4)
        f.pack(fill="x", pady=3)
        ttk.Entry(f, textvariable=self.v1["outdir"], width=34).grid(row=0, column=0, columnspan=2)
        ttk.Button(f, text="資料夾…", command=self.choose_outdir).grid(row=0, column=2, padx=3)
        self._row(f, 1, "案例名稱", self.v1["name"], 16)

        ttk.Button(left, text="校正（建立案例）", command=self.calibrate).pack(fill="x", pady=8)

        self.fig1 = Figure(figsize=(6, 5))
        self.ax1 = self.fig1.add_subplot(111)
        self.canvas1 = FigureCanvasTkAgg(self.fig1, right)
        NavigationToolbar2Tk(self.canvas1, right).update()
        self.canvas1.get_tk_widget().pack(fill="both", expand=True)
        self.canvas1.mpl_connect("button_press_event", self.on_click)
        for k in ("hx", "hu", "rx", "ru"):
            self.v1[k].trace_add("write", lambda *a: self.root.after_idle(self.draw_preview))
        self.draw_preview()

    # ------------------------------------------------------------------
    def choose_step(self):
        p = filedialog.askopenfilename(title="選擇頭戴 STEP", filetypes=[("STEP", "*.stp *.step"),
                                                                       ("全部", "*.*")],
                                       initialdir=self.cfg.get("dir_step"))
        if not p:
            return
        self.cfg["dir_step"] = str(Path(p).parent)
        self.v1["step"].set(p)
        if not self.v1["outdir"].get():
            self.v1["outdir"].set(str(Path(p).parent / (Path(p).stem + "_case")))
        self.v1["name"].set("headband")
        for k in ("hx", "hu", "rx", "ru"):
            self.v1[k].set("")
        self.load_preview()

    def choose_outdir(self):
        p = filedialog.askdirectory(title="案例資料夾", initialdir=self.v1["outdir"].get() or None)
        if p:
            self.v1["outdir"].set(p)

    def load_preview(self):
        from fem3d.gmsh_io import step_preview

        path = self.v1["step"].get()
        self.log(f"讀取 {Path(path).name} …")

        def done(pv):
            self.preview = pv
            try:
                fr = detect_frame(pv["points"])
            except ValueError as e:
                messagebox.showwarning(APP_NAME, str(e))
                fr = CadFrame("y", float(pv["bbox"][0]), True)
            self.v1["up"].set(fr.up)
            self.v1["x0"].set(f"{fr.x0:.3f}")
            self._frame_changed()
            b = pv["bbox"]
            self.log(f"範圍 X {b[0]:.1f}～{b[3]:.1f}、Y {b[1]:.1f}～{b[4]:.1f}、Z {b[2]:.1f}～{b[5]:.1f} mm；"
                     f"{'完整頭戴' if not fr.half else '右半邊'}，上方向 {fr.up.upper()}，"
                     f"對稱面 X = {fr.x0:.2f}")
            if pv["sewn"]:
                self.log("注意：STEP 只有曲面，已自動縫合成實體；建議在 CAD 確認後匯出實體")
            if pv["error"] is not None:
                self.log("\n[CAD 幾何問題]\n" + str(pv["error"]))
                messagebox.showwarning(APP_NAME, "STEP 有破面，位置已列在下方記錄並標在圖上（紅框）。\n"
                                                 "請在 CAD 修補後重新匯出。")
            self.draw_preview()

        self.worker.run(lambda: step_preview(path), done)

    def _frame_changed(self):
        up = self.v1["up"].get()
        self.lbl_hu.config(text=up.upper())
        self.lbl_ru.config(text=up.upper())
        try:
            x0 = float(self.v1["x0"].get())
        except ValueError:
            return
        half = self.preview is not None and self.preview["bbox"][0] >= x0 - 0.5
        self.frame1 = CadFrame(up, x0, half)
        self.lbl_model.config(text=("右半邊" if half else "完整頭戴") + "；側視圖：橫軸 X、縱軸 " + up.upper())
        self.draw_preview()

    def _cad_point(self, xv, uv):
        """介面上的 (X, 上方向座標) → CAD 3D 點（前後座標 = 0，換成模型座標時不影響）。"""
        x = _float(self.v1[xv].get(), "X")
        u = _float(self.v1[uv].get(), self.v1["up"].get().upper())
        return np.array([x, u, 0.0]) if self.v1["up"].get() == "y" else np.array([x, 0.0, u])

    def start_pick(self, what):
        if self.preview is None:
            messagebox.showinfo(APP_NAME, "請先選 STEP")
            return
        self.pick = what
        self.log("在側視圖上點一下：" + ("耳罩轉軸" if what == "hinge" else "剛體區起點"))

    def clear_rigid(self):
        self.v1["rx"].set("")
        self.v1["ru"].set("")

    def on_click(self, ev):
        if self.pick is None or ev.inaxes is not self.ax1 or ev.xdata is None:
            return
        if self.canvas1.toolbar is not None and self.canvas1.toolbar.mode:
            return                                       # 正在縮放/平移
        kx, ku = ("hx", "hu") if self.pick == "hinge" else ("rx", "ru")
        self.v1[kx].set(f"{ev.xdata:.2f}")
        self.v1[ku].set(f"{ev.ydata:.2f}")
        self.pick = None

    def draw_preview(self):
        ax = self.ax1
        ax.clear()
        ax.set_title("側視圖（CAD 座標）　點選位置：先按左邊「在圖上點選」", fontsize=9)
        if self.preview is None:
            ax.text(0.5, 0.5, "選擇 STEP 後顯示", ha="center", va="center", transform=ax.transAxes)
            self.canvas1.draw_idle()
            return
        iu = 1 if self.v1["up"].get() == "y" else 2
        P = self.preview["points"]
        ax.plot(P[:, 0], P[:, iu], ".", ms=1, color="0.55")
        try:
            x0 = float(self.v1["x0"].get())
            ax.axvline(x0, color="0.3", ls="--", lw=0.8)
        except ValueError:
            pass
        for xv, uv, col, lab in (("hx", "hu", "red", "轉軸"), ("rx", "ru", "orange", "剛體區起點")):
            try:
                x, u = float(self.v1[xv].get()), float(self.v1[uv].get())
            except ValueError:
                continue
            ax.plot([x], [u], "o", color=col, ms=8, mfc="none", mew=2)
            ax.annotate(lab, (x, u), xytext=(6, 6), textcoords="offset points", color=col)
        err = self.preview.get("error")
        if err is not None:
            for b in err.boxes:
                w, h = b[3] - b[0], b[3 + iu] - b[iu]
                pad = 0.01 * np.ptp(P[:, 0])
                ax.add_patch(Rectangle((b[0] - pad, b[iu] - pad), w + 2 * pad, h + 2 * pad,
                                       fill=False, ec="red", lw=1.5))
        ax.set_xlabel("X [mm]")
        ax.set_ylabel(self.v1["up"].get().upper() + " [mm]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        self.fig1.tight_layout()
        self.canvas1.draw_idle()

    # ------------------------------------------------------------------
    def calibrate(self):
        from fem3d.gmsh_io import CadError
        from fem3d.prepare import prepare

        try:
            step = self.v1["step"].get()
            if not step or not Path(step).exists():
                raise ValueError("請選擇 STEP 檔")
            if self.frame1 is None:
                raise ValueError("請確認座標（對稱面 X）")
            if self.preview is not None and self.preview.get("error") is not None:
                raise ValueError("STEP 有破面，請先修補（位置見記錄區、圖上紅框）")
            E = _float(self.v1["E"].get(), "楊氏係數 E")
            nu = _float(self.v1["nu"].get(), "蒲松比 ν")
            yld = _float(self.v1["yld"].get(), "降伏強度", required=False)
            size = _float(self.v1["size"].get(), "網格尺寸")
            hinge = self.frame1.to_model(self._cad_point("hx", "hu"))
            rigid = None
            if self.v1["rx"].get().strip() or self.v1["ru"].get().strip():
                rigid = self.frame1.to_model(self._cad_point("rx", "ru"))[:2]
            out = Path(self.v1["outdir"].get().strip() or Path(step).parent / "case")
            name = self.v1["name"].get().strip() or "headband"
        except ValueError as e:
            messagebox.showerror(APP_NAME, str(e))
            return
        fr = self.frame1
        opening0 = 2 * hinge[0]
        self.log(f"\n=== 校正：{Path(step).name}（約 1 分鐘）===")
        self.log(f"轉軸（模型座標）x = {hinge[0]:.2f}、y = {hinge[1]:.2f}；初始開口 {opening0:.1f} mm")

        def job():
            return prepare(E, nu, hinge[:2], rigid_from=rigid, mesh=step, out=out, name=name,
                           up=fr.up, mesh_size=size, yield_strength=yld, x0=float(fr.x0),
                           load={"target_opening": round(opening0 + 40.0, 1)})

        def done(res):
            ratio = res["compliance"] / res["beam_compliance"]
            self.log(f"完成：{res['toml']}")
            self.log(f"梁理論高估勁度 {ratio:.2f} 倍（≈ 1：斷面幾乎不變形；越大 ㄇ 效應越強）")
            self._store_settings()
            save_settings(self.cfg)
            self.v2["case"].set(str(res["toml"]))
            self.open_case(str(res["toml"]))
            self.nb.select(self.tab2)

        def error(e):
            if isinstance(e, CadError):
                self.log("\n[CAD 幾何問題]\n" + str(e))
                if self.preview is not None:
                    self.preview["error"] = e
                    self.draw_preview()
                messagebox.showwarning(APP_NAME, "STEP 幾何有問題，位置已列在記錄區並標在圖上。")
                return True
            return False

        self.worker.run(job, done, error)

    # ==================================================================
    # 分頁 2：夾持力
    # ==================================================================
    def _build_tab2(self):
        self.v2 = dict(case=tk.StringVar(value=self.cfg.get("t2_case", "")), E=tk.StringVar(),
                       yld=tk.StringVar(), target=tk.StringVar(), steps=tk.StringVar(value="20"))
        self.case = None          # dict：q, cfg, path, frame, surface
        self.result = None
        self.smap = None
        self.compare = []         # [(名稱, 開口, 力)]

        left = scrollable(self.tab2)
        right = ttk.Frame(self.tab2)
        right.pack(side="left", fill="both", expand=True)

        f = ttk.LabelFrame(left, text="案例", padding=4)
        f.pack(fill="x", pady=3)
        ttk.Entry(f, textvariable=self.v2["case"], width=34).grid(row=0, column=0, columnspan=2)
        ttk.Button(f, text="開啟…", command=self.choose_case).grid(row=0, column=2, padx=3)
        self.lbl_case = ttk.Label(f, text="", foreground="gray", justify="left")
        self.lbl_case.grid(row=1, column=0, columnspan=3, sticky="w")

        f = ttk.LabelFrame(left, text="條件", padding=4)
        f.pack(fill="x", pady=3)
        self._row(f, 0, "楊氏係數 E", self.v2["E"], 10, "MPa")
        self._row(f, 1, "降伏強度 σy", self.v2["yld"], 10, "MPa（可空白）")
        self._row(f, 2, "目標開口", self.v2["target"], 10, "mm（左右轉軸距離）")
        self._row(f, 3, "步數", self.v2["steps"], 10)
        ttk.Button(left, text="計算", command=self.compute).pack(fill="x", pady=6)

        self.lbl_res = ttk.Label(left, text="", justify="left", font=("", 10, "bold"))
        self.lbl_res.pack(fill="x", pady=3)
        self.lbl_warn = ttk.Label(left, text="", justify="left", foreground="red", wraplength=260)
        self.lbl_warn.pack(fill="x")

        f = ttk.LabelFrame(left, text="輸出", padding=4)
        f.pack(fill="x", pady=3)
        ttk.Button(f, text="3D 實體…", command=self.show_3d).grid(row=0, column=0, sticky="we", padx=2, pady=2)
        ttk.Button(f, text="匯出 STL…", command=self.export_stl).grid(row=0, column=1, sticky="we", padx=2)
        ttk.Button(f, text="匯出 CSV + PNG…", command=self.export_csv).grid(row=1, column=0, columnspan=2,
                                                                         sticky="we", padx=2, pady=2)

        f = ttk.LabelFrame(left, text="比較（疊加曲線）", padding=4)
        f.pack(fill="x", pady=3)
        ttk.Button(f, text="加入目前結果", command=self.add_compare).grid(row=0, column=0, padx=2)
        ttk.Button(f, text="清除", command=self.clear_compare).grid(row=0, column=1, padx=2)
        self.lst_cmp = tk.Listbox(f, height=5, width=34)
        self.lst_cmp.grid(row=1, column=0, columnspan=2, pady=2)

        bar = ttk.Frame(right)
        bar.pack(fill="x", side="bottom")
        self.fig2 = Figure(figsize=(9, 5))
        self.ax_f = self.fig2.add_subplot(121)
        self.ax_s = self.fig2.add_subplot(122)
        self.canvas2 = FigureCanvasTkAgg(self.fig2, right)
        NavigationToolbar2Tk(self.canvas2, right).update()
        self.canvas2.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(bar, text="變形顯示：").pack(side="left")
        self.k_var = tk.IntVar(value=0)
        self.scale = ttk.Scale(bar, from_=0, to=1, orient="horizontal",
                               command=lambda v: self._set_step(int(float(v) + 0.5)))
        self.scale.pack(side="left", fill="x", expand=True, padx=6)
        self.lbl_step = ttk.Label(bar, text="", width=40)
        self.lbl_step.pack(side="left")
        self.draw_result()
        if self.v2["case"].get() and Path(self.v2["case"].get()).exists():
            try:
                self.open_case(self.v2["case"].get())
            except Exception as e:                   # noqa: BLE001
                self.log(f"無法開啟上次的案例：{e}")

    # ------------------------------------------------------------------
    def choose_case(self):
        p = filedialog.askopenfilename(title="開啟案例（.toml）", filetypes=[("案例", "*.toml")],
                                       initialdir=self.cfg.get("dir_case"))
        if p:
            self.cfg["dir_case"] = str(Path(p).parent)
            self.v2["case"].set(p)
            self.open_case(p)

    def open_case(self, path):
        path = Path(path)
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        q, spread, steps = load_case(path)
        cad = cfg.get("cad", {})
        frame = CadFrame(cad.get("up", "y"), float(cad.get("x0", 0.0)))
        surf = cfg["headband"].get("surface")
        surface = load_surface(path.parent / surf) if surf and (path.parent / surf).exists() else None
        self.case = dict(q=q, cfg=cfg, path=path, frame=frame, surface=surface)
        hb = cfg["headband"]
        self.v2["E"].set(f"{hb['E']:g}")
        self.v2["yld"].set(f"{hb['yield']:g}" if hb.get("yield") else "")
        self.v2["target"].set(f"{2 * (q.hinge[0] + spread):.1f}")
        self.v2["steps"].set(str(steps))
        hc = frame.to_cad(q.hinge)
        self.lbl_case.config(text=f"{path.parent.name}/{path.name}\n初始開口 {2 * q.hinge[0]:.1f} mm；"
                                  f"轉軸 CAD ({hc[0]:.1f}, {hc[1]:.1f}, {hc[2]:.1f})\n"
                                  f"C = {hb.get('curl_C', 0):g}；{'有' if surface else '無'}實體外表面")
        self.result, self.smap = None, None
        self.log(f"開啟案例：{path}")
        self.draw_result()

    def compute(self):
        if self.case is None:
            messagebox.showinfo(APP_NAME, "請先開啟案例")
            return
        try:
            E = _float(self.v2["E"].get(), "楊氏係數 E")
            yld = _float(self.v2["yld"].get(), "降伏強度", required=False)
            target = _float(self.v2["target"].get(), "目標開口")
            steps = int(_float(self.v2["steps"].get(), "步數"))
        except ValueError as e:
            messagebox.showerror(APP_NAME, str(e))
            return
        q = self.case["q"]
        spread = target / 2 - q.hinge[0]
        if spread <= 0:
            messagebox.showerror(APP_NAME, f"目標開口必須大於初始開口 {2 * q.hinge[0]:.1f} mm")
            return
        q.band.E, q.band.yield_strength = E, yld
        self.log(f"\n=== 計算：每側撐開 {spread:.2f} mm，{steps} 步 ===")

        def done(r):
            self.result = r
            self.smap = None
            self.log("開口[mm]  撐開/側[mm]  夾持力[N]  夾持力[gf]  頭戴最大應力[MPa]")
            for i in range(len(r.force)):
                self.log(f"{r.opening[i]:8.1f} {r.spread[i]:11.2f} {r.force[i]:10.3f} "
                         f"{r.force[i] / GF:11.0f} {r.band_stress[i]:14.1f}")
            self.scale.config(to=len(r.force) - 1)
            self.scale.set(len(r.force) - 1)
            F = r.force[-1]
            self.lbl_res.config(text=f"開口 {r.opening[-1]:.1f} mm\n夾持力 {F:.3f} N（{F / GF:.0f} gf）")
            warn = []
            if yld and np.nanmax(r.band_stress) > yld:
                k = int(np.argmax(r.band_stress > yld))
                warn.append(f"開口 {r.opening[k]:.1f} mm 起應力超過降伏（{np.nanmax(r.band_stress):.0f} > "
                            f"{yld:g} MPa）：實際夾持力會比較低")
            self.lbl_warn.config(text="\n".join(warn))
            self.draw_result()

        self.worker.run(lambda: q.run(spread, n_steps=steps), done)

    # ------------------------------------------------------------------
    def _set_step(self, k):
        if self.result is None:
            return
        k = max(0, min(k, len(self.result.force) - 1))
        if k != self.k_var.get() or not self.lbl_step.cget("text"):
            self.k_var.set(k)
            self.draw_result()

    def _deformed_surface(self, k):
        """第 k 步的完整頭戴外表面（模型座標）；沒有外表面資料時 None。"""
        if self.case is None or self.case["surface"] is None or self.result is None:
            return None
        xyz, tri = self.case["surface"]
        if self.smap is None:
            self.smap = SurfaceMap(xyz, self.result.shapes[0][0])
        x = self.smap.deform(self.result.shapes[k][0], self.result.band_rot[k])
        return mirror(x, tri)

    def draw_result(self):
        self.fig2.clear()                                  # 整張重建（副座標軸 gf 不會累積）
        gs = self.fig2.add_gridspec(1, 2, width_ratios=[1, 1.25])
        af = self.ax_f = self.fig2.add_subplot(gs[0])
        as_ = self.ax_s = self.fig2.add_subplot(gs[1])
        for name, o, F in self.compare:
            af.plot(o, F, "-", lw=1.5, label=name)
        r = self.result
        k = self.k_var.get()
        if r is not None:
            af.plot(r.opening, r.force, "o-", ms=3, color="k", label="目前")
            af.plot([r.opening[k]], [r.force[k]], "o", ms=9, mfc="none", mec="red", mew=2)
        af.set_xlabel("開口（左右轉軸距離）[mm]")
        af.set_ylabel("單側夾持力 [N]")
        af.grid(alpha=0.3)
        if r is not None or self.compare:
            af.legend(fontsize=8)
            sec = af.secondary_yaxis("right", functions=(lambda f: f / GF, lambda g: g * GF))
            sec.set_ylabel("[gf]")
        if r is not None:
            surf = self._deformed_surface(k)
            pts = []
            if surf is not None:                          # 實體外表面投影（填色）
                x0, tri = mirror(*self.case["surface"])
                xk, _ = surf
                as_.add_collection(PolyCollection(x0[tri][:, :, :2], facecolor="0.8", edgecolor="none"))
                as_.add_collection(PolyCollection(xk[tri][:, :, :2], facecolor="C0", edgecolor="none",
                                                  alpha=0.75))
                pts += [x0[:, :2], xk[:, :2]]
                as_.set_title(f"灰：原形狀　藍：開口 {r.opening[k]:.1f} mm", fontsize=8)
            else:                                         # 沒有外表面：畫中心線
                for kk, col, lw in ((0, "0.6", 1.5), (k, "C0", 2.5)):
                    band, _, arm = r.shapes[kk]
                    for sgn in (1, -1):
                        as_.plot(sgn * band[:, 0], band[:, 1], color=col, lw=lw)
                        as_.plot(sgn * arm[:, 0], arm[:, 1], color=col, lw=lw * 0.6, ls="--")
                        pts.append(np.column_stack([sgn * band[:, 0], band[:, 1]]))
                as_.set_title(f"灰：原形狀　藍：開口 {r.opening[k]:.1f} mm（虛線 = 剛性臂）", fontsize=8)
            for kk, col in ((0, "0.4"), (k, "C3")):       # 轉軸
                h = r.shapes[kk][2][1]
                as_.plot([h[0], -h[0]], [h[1]] * 2, "o", color=col, ms=5)
                pts.append(np.array([[h[0], h[1]], [-h[0], h[1]]]))
            P = np.vstack(pts)
            lo, hi = P.min(0), P.max(0)
            pad = 0.05 * (hi - lo).max()
            as_.set_xlim(lo[0] - pad, hi[0] + pad)
            as_.set_ylim(lo[1] - pad, hi[1] + pad)
            self.lbl_step.config(text=f"撐開/側 {r.spread[k]:.1f} mm、開口 {r.opening[k]:.1f} mm、"
                                      f"{r.force[k]:.3f} N")
        as_.set_aspect("equal", adjustable="box")
        as_.grid(alpha=0.3)
        as_.set_xlabel("X [mm]")
        as_.set_ylabel("Y（上）[mm]")
        self.fig2.tight_layout()
        self.canvas2.draw_idle()

    # ------------------------------------------------------------------
    def add_compare(self):
        if self.result is None:
            return
        name = f"{self.case['path'].parent.name}  E={self.v2['E'].get()}"
        self.compare.append((name, self.result.opening.copy(), self.result.force.copy()))
        self.lst_cmp.insert("end", name)
        self.draw_result()

    def clear_compare(self):
        self.compare.clear()
        self.lst_cmp.delete(0, "end")
        self.draw_result()

    def export_csv(self):
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(title="匯出 CSV", defaultextension=".csv",
                                         initialdir=str(self.case["path"].parent),
                                         initialfile=self.case["path"].stem + "_result.csv",
                                         filetypes=[("CSV", "*.csv")])
        if not p:
            return
        self.result.to_csv(p)
        png = str(Path(p).with_suffix(".png"))
        self.fig2.savefig(png, dpi=150)
        self.log(f"已匯出 {p}、{png}")

    def export_stl(self):
        k = self.k_var.get()
        surf = self._deformed_surface(k)
        if surf is None:
            messagebox.showinfo(APP_NAME, "需要先計算，且案例要有實體外表面（由 STEP 建立的案例）")
            return
        p = filedialog.asksaveasfilename(title="匯出變形後的 STL", defaultextension=".stl",
                                         initialdir=str(self.case["path"].parent),
                                         initialfile=f"deformed_{self.result.opening[k]:.0f}mm.stl",
                                         filetypes=[("STL", "*.stl")])
        if not p:
            return
        xyz = self.case["frame"].to_cad(surf[0])        # 換回 CAD 座標（鏡射後兩邊對稱於 x0）
        write_stl(p, xyz, surf[1])
        self.log(f"已匯出 {p}（CAD 座標、完整頭戴、開口 {self.result.opening[k]:.1f} mm）")

    def show_3d(self):
        k = self.k_var.get()
        surf = self._deformed_surface(k)
        if surf is None:
            messagebox.showinfo(APP_NAME, "需要先計算，且案例要有實體外表面（由 STEP 建立的案例）")
            return
        View3D(self.root, surf, mirror(*self.case["surface"]),
               f"開口 {self.result.opening[k]:.1f} mm、夾持力 {self.result.force[k]:.3f} N")


class View3D:
    """3D 實體（matplotlib）：模型 X → 圖 x、Z（前後）→ 圖 y、Y（上）→ 圖 z。滑鼠拖曳可旋轉。"""

    def __init__(self, root, surf, orig, title):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        top = tk.Toplevel(root)
        top.title("3D 實體 — " + title)
        top.geometry("900x700")
        show_orig = tk.BooleanVar(value=True)
        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        canvas = FigureCanvasTkAgg(fig, top)
        NavigationToolbar2Tk(canvas, top).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        def faces(xyz, tri):
            v = xyz[tri][:, :, [0, 2, 1]]
            n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
            light = np.abs(n @ np.array([0.3, -0.6, 0.75]))
            return v, light

        def draw():
            ax.clear()
            v, li = faces(*surf)
            col = np.column_stack([0.15 + 0.5 * li, 0.35 + 0.5 * li, 0.55 + 0.45 * li, np.ones_like(li)])
            ax.add_collection3d(Poly3DCollection(v, facecolors=np.clip(col, 0, 1), edgecolors="none"))
            allv = v.reshape(-1, 3)
            if show_orig.get():
                vo, _ = faces(*orig)
                ax.add_collection3d(Poly3DCollection(vo, facecolors=(0.6, 0.6, 0.6, 0.12),
                                                     edgecolors="none"))
                allv = np.vstack([allv, vo.reshape(-1, 3)])
            lo, hi = allv.min(0), allv.max(0)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(hi - lo)
            ax.set_xlabel("X")
            ax.set_ylabel("Z（前後）")
            ax.set_zlabel("Y（上）")
            ax.set_title(title, fontsize=9)
            canvas.draw_idle()

        ax.view_init(elev=15, azim=-70)
        ttk.Checkbutton(top, text="顯示原形狀（淡灰）", variable=show_orig, command=draw).pack(anchor="w")
        draw()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
