"""側欄晶圓對位 workflow 區塊。"""

import tkinter as tk


def build_workflow_panel(parent, app):
    """建立 Align workflow 標題與容器,延遲呼叫 app._init_align_workflow。"""
    wf_hdr = tk.Label(parent, text="Align workflow", font=app._font_bold,
                      fg="#7eb8f7", bg="#16213e")
    wf_hdr.pack(anchor=tk.W, pady=(8, 2))
    app._workflow_frame = tk.Frame(parent, bg="#16213e")
    app._workflow_frame.pack(fill=tk.X, pady=(0, 4))
    app.lbl_deskew = None
    app.btn_roi_view = None
    app.btn_deskew_view = None
    app._btn_deskew_lock = None
    app._wa_panel = None
    app.root.after_idle(app._init_align_workflow)
    return wf_hdr, app._workflow_frame
