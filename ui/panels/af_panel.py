"""側欄自動對焦 (AF) 折疊面板。"""

import tkinter as tk
from tkinter import ttk


def build_af_panel(parent, app):
    """建立 Autofocus 折疊區塊,掛在 app 上 lbl_af_state / focus_graph 等。"""
    app._af_collapsed = False
    af_hdr = tk.Label(parent, text="v Autofocus (Z)", font=app._font_bold,
                      fg="#7eb8f7", bg="#16213e", cursor="hand2")
    af_hdr.pack(anchor=tk.W, pady=(6, 2))
    af_frame = tk.Frame(parent, bg="#16213e")
    af_frame.pack(fill=tk.X, pady=2)

    app.btn_af = app._btn("Start autofocus", "#e67e22", "#f39c12",
                          app._toggle_af, af_frame, state=tk.DISABLED,
                          compact=True)
    # 0925:演算法切換 / 全自動測試 / 重設學習值
    algo_row = tk.Frame(af_frame, bg="#16213e")
    algo_row.pack(fill=tk.X, pady=(2, 2))
    tk.Label(algo_row, text="Algorithm", fg="#7eb8f7", bg="#16213e",
             font=app._font_base, anchor=tk.W).pack(side=tk.LEFT)
    try:
        from autofocus_controller import ALGO_CHOICES
        names = [n for n, _ in ALGO_CHOICES]
    except Exception:
        names = []
    app.cb_algo = ttk.Combobox(algo_row, state="readonly", width=12, values=names)
    app.cb_algo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
    app.cb_algo.set(getattr(app.af, "ALGO", "legacy"))
    app.cb_algo.bind("<<ComboboxSelected>>", lambda e: app._switch_algo(app.cb_algo.get()))
    btn_row = tk.Frame(af_frame, bg="#16213e")
    btn_row.pack(fill=tk.X, pady=(0, 2))
    app.btn_autotest = app._btn("Autotest ×5", "#16a085", "#1abc9c", app._start_autotest, btn_row, compact=True)
    app.btn_autotest.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
    app.btn_reset_learn = app._btn("Reset learned", "#5d6d7e", "#85929e", app._reset_learned, btn_row, compact=True)
    app.btn_reset_learn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
    # 1001:遠近階梯測試(先對焦 → 回焦點往轉糊方向 3000~36000 step 再對焦,共 9 次;只有 *2 版本支援)
    app.btn_ladder = app._btn("Blur ladder test", "#7d3c98", "#a569bd", app._start_ladder, af_frame, compact=True)
    app.btn_ladder.pack(fill=tk.X, pady=(0, 2))
    # 1011:測試引導 — 選位置 → 按「開始對焦」;起點在焦點哪一側、離多遠由程式自己算(10/08 的方向鈕和實際對不上)
    tag_row = tk.Frame(af_frame, bg="#16213e")
    tag_row.pack(fill=tk.X, pady=(0, 2))
    tk.Label(tag_row, text="Test pos.", fg="#7eb8f7", bg="#16213e", font=app._font_base, anchor=tk.W).pack(side=tk.LEFT)
    app.cb_pos = ttk.Combobox(tag_row, state="readonly", width=3, values=["A", "B", "C", "D"])
    app.cb_pos.set("A")
    app.cb_pos.pack(side=tk.LEFT, padx=(6, 6))
    app.btn_af_test = app._btn("Start AF", "#2471a3", "#3498db", app._toggle_af, tag_row, compact=True)
    app.btn_af_test.pack(side=tk.LEFT, fill=tk.X, expand=True)
    # 測試進度格:這個演算法 + 這個位置,起點在 Z− / Z+ 側 × 距離四級,各成功幾次 / 做了幾次
    tally = tk.Frame(af_frame, bg="#0f1a33", highlightthickness=1, highlightbackground="#2c3e50")
    tally.pack(fill=tk.X, pady=(0, 2))
    tk.Label(tally, text="Test tally (this algorithm, this position)", fg="#7eb8f7", bg="#0f1a33",
             font=app._font_small, anchor=tk.W).grid(row=0, column=0, columnspan=6, sticky="we")
    for j, name in enumerate(("near", "mid", "far", "v.far")):
        tk.Label(tally, text=name, fg="#9fb3c8", bg="#0f1a33", font=app._font_small,
                 width=5).grid(row=1, column=j + 1)
    app.lbl_tally = {}
    for i, side in enumerate(("Z-", "Z+")):
        tk.Label(tally, text=side, fg="#9fb3c8", bg="#0f1a33", font=app._font_small,
                 width=3).grid(row=i + 2, column=0)
        for j, cls in enumerate(("near", "mid", "far", "vfar")):
            lb = tk.Label(tally, text="0/0", fg="#e2e2e2", bg="#0f1a33", font=app._font_small, width=5)
            lb.grid(row=i + 2, column=j + 1)
            app.lbl_tally[(side, cls)] = lb
    app.lbl_tally_fail = tk.Label(tally, text="Not found: 0", fg="#e2e2e2", bg="#0f1a33",
                                  font=app._font_small, anchor=tk.W)
    app.lbl_tally_fail.grid(row=4, column=0, columnspan=4, sticky="w")
    app.btn_tally_clear = app._btn("Clear", "#5d6d7e", "#85929e", app._tally_clear, tally, compact=True)
    app.btn_tally_clear.grid(row=4, column=4, columnspan=2, sticky="e")
    tk.Label(tally, text="near <5k · mid 5k-15k · far 15k-30k · v.far >30k step", fg="#7f8c9b", bg="#0f1a33",
             font=app._font_small, anchor=tk.W).grid(row=5, column=0, columnspan=6, sticky="we")

    app.lbl_af_state = tk.Label(af_frame, text="State:  --",
                                fg="#f39c12", bg="#16213e", font=app._font_base,
                                anchor=tk.W)
    app.lbl_af_state.pack(fill=tk.X)
    app.lbl_af_best = tk.Label(af_frame, text="Best score:  --",
                               fg="#2ecc71", bg="#16213e", font=app._font_base,
                               anchor=tk.W)
    app.lbl_af_best.pack(fill=tk.X)
    app.lbl_af_result = tk.Label(af_frame, text="Result:  --", fg="#e2e2e2", bg="#16213e",
                                 font=app._font_base, anchor=tk.W)
    app.lbl_af_result.pack(fill=tk.X)
    app.lbl_af_z = tk.Label(af_frame, text="Z (AF est.):  --", fg="#7f8c9b", bg="#16213e",
                            font=app._font_small, anchor=tk.W)
    app.lbl_af_z.pack(fill=tk.X)
    app.focus_graph = tk.Canvas(af_frame, height=72, bg="#0f0f23",
                                highlightthickness=1, highlightbackground="#2c3e50")
    app.focus_graph.pack(fill=tk.X, pady=(4, 2))
    tk.Label(af_frame, text="Live focus (peak = sharpest)",
             fg="#7f8c9b", bg="#16213e", font=app._font_small,
             anchor=tk.W).pack(fill=tk.X)

    def _toggle_af_sec(_=None):
        app._af_collapsed = not app._af_collapsed
        if app._af_collapsed:
            af_frame.pack_forget()
            af_hdr.config(text="> Autofocus (Z)")
        else:
            af_frame.pack(fill=tk.X, pady=2, after=af_hdr)
            af_hdr.config(text="v Autofocus (Z)")

    af_hdr.bind("<Button-1>", _toggle_af_sec)
    return af_hdr, af_frame
