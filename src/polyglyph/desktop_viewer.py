"""True High-DPI Crystal-Sharp Desktop Viewer (22-LOD Scroll + Ctrl+Scroll 5x Zoom + Pan)."""

import ctypes
from pathlib import Path
import sys
from typing import Optional
import webbrowser

import tkinter as tk
from PIL import Image, ImageTk

from polyglyph.core_engine import (
    PolyGlyphPyramid,
    render_face_heatmap_image,
    render_lod_image,
)

VIEW_MODES = [
    ("pure_dark",   "Pure Dark"),
    ("pure_paper",  "Paper Ink"),
    ("shaded_mono", "Shaded Mono"),
    ("photo_color", "Photo Color"),
    ("cat_flat",    "5-Cat Map"),
]


def _enable_windows_high_dpi() -> None:
    """Stop Windows DWM from stretching/blurring the entire Tkinter app on 125%/150% displays!"""
    if not sys.platform.startswith("win"):
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-Monitor DPI Aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def launch_desktop_viewer(pyramid: PolyGlyphPyramid, out_dir: Path, html_path: Optional[Path] = None) -> None:
    _enable_windows_high_dpi()

    root = tk.Tk()
    root.title(f"PolyGlyph v4.3 HD — {pyramid.source_name} (Scroll: Re-Model | Ctrl+Scroll: Zoom)")
    root.configure(bg="#050508")
    try:
        root.state("zoomed")
    except Exception:
        root.geometry("1440x900")

    state = {
        "lod": int(len(pyramid.levels) * 0.50),
        "mode": "pure_dark",
        "face_map": False,
        "show_hud": True,
        "zoom": 1.0,
        "pan_x": 0.0,
        "pan_y": 0.0,
        "drag_start": None,
        "disp_cache": {},
        "last_key_dims": (0, 0),
        "tk_photo": None,
        "status_msg": "",
    }
    heatmap_pil = render_face_heatmap_image(pyramid, max_side=1600)

    canvas = tk.Canvas(root, bg="#050508", highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    hud_frame = tk.Frame(root, bg="#0d0f16", bd=0)
    hud_frame.pack(fill="x", side="bottom")

    hud_left = tk.Label(
        hud_frame, text="", fg="#eef0f6", bg="#0d0f16",
        font=("Consolas", 10, "bold"), anchor="w", padx=12, pady=8,
    )
    hud_left.pack(side="left", fill="x", expand=True)

    btn_bar = tk.Frame(hud_frame, bg="#0d0f16", padx=8, pady=6)
    btn_bar.pack(side="right")

    mode_buttons = {}

    def select_mode(m_key: str) -> None:
        state["mode"] = m_key
        state["face_map"] = False
        state["status_msg"] = ""
        redraw()

    def toggle_face() -> None:
        state["face_map"] = not state["face_map"]
        state["status_msg"] = ""
        redraw()

    def reset_zoom() -> None:
        state["zoom"] = 1.0
        state["pan_x"] = 0.0
        state["pan_y"] = 0.0
        state["disp_cache"].clear()
        redraw()

    def step_lod(delta: int) -> None:
        nxt = max(0, min(len(pyramid.levels) - 1, state["lod"] + delta))
        if nxt != state["lod"] or state["face_map"]:
            state["lod"] = nxt
            state["face_map"] = False
            state["status_msg"] = ""
            redraw()

    def save_current() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        lvl = pyramid.levels[state["lod"]]
        tag = "face_map" if state["face_map"] else state["mode"]
        fname = f"{pyramid.source_name}_LOD{state['lod']+1:02d}_{lvl.cols}x{lvl.rows}_{tag}.png"
        img = heatmap_pil if state["face_map"] else render_lod_image(pyramid, state["lod"], color_mode=state["mode"])
        img.save(out_dir / fname, format="PNG", optimize=True)
        state["status_msg"] = f"Saved: {fname}"
        redraw()

    def open_web() -> None:
        if html_path and html_path.exists():
            webbrowser.open(html_path.resolve().as_uri())
            state["status_msg"] = "Opened Web"
            redraw()

    btn_style = dict(
        bg="#1a1e2a", fg="#dce0ea", activebackground="#2b3348", activeforeground="#ffffff",
        relief="flat", bd=0, padx=8, pady=4, font=("Consolas", 9, "bold"), cursor="hand2",
    )

    tk.Button(btn_bar, text="Bigger -", command=lambda: step_lod(-1), **btn_style).pack(side="left", padx=2)
    tk.Button(btn_bar, text="Finer +", command=lambda: step_lod(1), **btn_style).pack(side="left", padx=(2, 8))

    for m_key, m_label in VIEW_MODES:
        b = tk.Button(btn_bar, text=m_label, command=lambda mk=m_key: select_mode(mk), **btn_style)
        b.pack(side="left", padx=2)
        mode_buttons[m_key] = b

    btn_face = tk.Button(btn_bar, text="Face Map", command=toggle_face, **btn_style)
    btn_face.pack(side="left", padx=2)

    tk.Button(
        btn_bar, text="Save PNG", command=save_current,
        bg="#1b3024", fg="#a6f5c9", activebackground="#2a4836", activeforeground="#ffffff",
        relief="flat", bd=0, padx=8, pady=4, font=("Consolas", 9, "bold"), cursor="hand2",
    ).pack(side="left", padx=2)

    if html_path is not None:
        tk.Button(
            btn_bar, text="Web", command=open_web,
            bg="#261f3b", fg="#dab8ff", activebackground="#3a2f59", activeforeground="#ffffff",
            relief="flat", bd=0, padx=8, pady=4, font=("Consolas", 9, "bold"), cursor="hand2",
        ).pack(side="left", padx=2)

    def redraw(_event=None) -> None:
        cw = max(120, canvas.winfo_width())
        ch = max(120, canvas.winfo_height())
        base_w = max(80, cw - 20)
        base_h = max(80, ch - 20)

        zoom = state["zoom"]
        target_box = (int(round(base_w * zoom)), int(round(base_h * zoom)))

        if target_box != state["last_key_dims"]:
            state["disp_cache"].clear()
            state["last_key_dims"] = target_box

        is_paper = (not state["face_map"]) and (state["mode"] == "pure_paper")
        canvas.configure(bg="#e8e5dc" if is_paper else "#050508")

        if state["face_map"]:
            iw, ih = heatmap_pil.size
            sc = min(target_box[0] / float(iw), target_box[1] / float(ih))
            disp = heatmap_pil.resize((max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))), Image.Resampling.LANCZOS)
        else:
            key = (state["lod"], state["mode"])
            if key not in state["disp_cache"]:
                # Render directly from 64x96 Ultra-HD master tiles at exact physical pixel size!
                state["disp_cache"][key] = render_lod_image(pyramid, state["lod"], color_mode=state["mode"], fit_box=target_box)
            disp = state["disp_cache"][key]

        # Clamp pan cleanly when zoomed
        if zoom <= 1.01:
            state["pan_x"], state["pan_y"] = 0.0, 0.0

        photo = ImageTk.PhotoImage(disp)
        state["tk_photo"] = photo
        canvas.delete("all")
        canvas.create_image(int(cw // 2 + state["pan_x"]), int(ch // 2 + state["pan_y"]), image=photo, anchor="center")

        lvl = pyramid.levels[state["lod"]]
        sp, dv = lvl.script_pcts, lvl.diversity_stats
        z_txt = f" | Zoom {zoom*100:.0f}%" if zoom > 1.01 else ""
        extra = f" | {state['status_msg']}" if state["status_msg"] else ""
        hud_left.config(
            text=(
                f"LOD {state['lod']+1:02d}/{len(pyramid.levels):02d} ({lvl.cols}x{lvl.rows}) | "
                f"{lvl.iris_mode_info} | FaceSYM {lvl.face_sym_pct:4.1f}% | "
                f"EN {sp['EN']:4.1f} RU {sp['RU']:4.1f} AR {sp['AR']:4.1f} HI {sp['HI']:4.1f} SYM {sp['SYM']:4.1f}% | "
                f"DIV {dv['gain_pct']:+4.1f}%{z_txt}{extra}"
            )
        )

        for mk, btn in mode_buttons.items():
            active = (not state["face_map"]) and (state["mode"] == mk)
            btn.configure(bg="#276996" if active else "#1a1e2a", fg="#ffffff" if active else "#c8cdd9")
        btn_face.configure(bg="#276996" if state["face_map"] else "#1a1e2a", fg="#ffffff" if state["face_map"] else "#c8cdd9")

    def on_wheel(event) -> None:
        # Ctrl + Wheel = optical zoom (100%..500%) to inspect any character up close!
        ctrl_held = bool(event.state & 0x0004)
        delta = 1 if event.delta > 0 else -1
        if ctrl_held:
            new_z = max(1.0, min(5.0, state["zoom"] * (1.22 if delta > 0 else (1.0 / 1.22))))
            if new_z <= 1.05:
                new_z = 1.0
            state["zoom"] = new_z
            redraw()
        else:
            step_lod(delta)

    def on_drag_start(event) -> None:
        state["drag_start"] = (event.x, event.y, state["pan_x"], state["pan_y"])

    def on_drag_move(event) -> None:
        if state["drag_start"] is None or state["zoom"] <= 1.01:
            return
        sx, sy, px0, py0 = state["drag_start"]
        state["pan_x"] = px0 + (event.x - sx)
        state["pan_y"] = py0 + (event.y - sy)
        redraw()

    def on_key(event) -> None:
        k = (event.keysym or "").lower()
        if k in ("q", "escape"):
            root.destroy()
        elif k in ("up", "right", "plus", "equal"):
            step_lod(1)
        elif k in ("down", "left", "minus"):
            step_lod(-1)
        elif k == "0":
            reset_zoom()
        elif k == "m":
            keys = [m[0] for m in VIEW_MODES]
            select_mode(keys[(keys.index(state["mode"]) + 1) % len(keys)])
        elif k == "i":
            select_mode("pure_dark" if state["mode"] == "pure_paper" else "pure_paper")
        elif k == "f":
            toggle_face()
        elif k == "h":
            state["show_hud"] = not state["show_hud"]
            if state["show_hud"]:
                hud_frame.pack(fill="x", side="bottom")
            else:
                hud_frame.pack_forget()
            root.after(10, redraw)
        elif k == "s":
            save_current()
        elif k == "w":
            open_web()

    root.bind("<MouseWheel>", on_wheel)
    root.bind("<Button-4>", lambda _e: step_lod(1))
    root.bind("<Button-5>", lambda _e: step_lod(-1))
    canvas.bind("<ButtonPress-1>", on_drag_start)
    canvas.bind("<B1-Motion>", on_drag_move)
    canvas.bind("<Double-Button-1>", lambda _e: reset_zoom())
    root.bind("<Key>", on_key)
    canvas.bind("<Configure>", redraw)
    root.after(80, redraw)
    root.mainloop()