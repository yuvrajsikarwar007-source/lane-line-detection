

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2, time, threading, queue, os, sys, traceback

from main import LaneDetector, DEFAULT_PARAMS, VIEW_MODES


FRAME_W, FRAME_H = 580, 435
DELAY_MS         = 28
DEFAULT_VIDEO    = "challenge1.mp4"


_DEFAULT_PARAMS  = dict(DEFAULT_PARAMS)
detector         = LaneDetector()


cap           = None
video_path    = DEFAULT_VIDEO
playing       = False
saving        = False
total_frames  = 0
current_frame = 0
_seeking      = False
_last_frame   = None

status_q       = queue.Queue()
save_progress_q = queue.Queue()

_last_time   = time.time()
_frame_count = 0
_fps_disp    = 0.0



def _safe_resize(img, size):
    try:
        return cv2.resize(img, size)
    except Exception:
        return None


def _release_capture():
    global cap
    if cap is not None and cap.isOpened():
        cap.release()
    cap = None


def _open_video(path: str):
    """Open VideoCapture, read metadata, reset detection state."""
    global cap, total_frames, current_frame, _last_frame
    _release_capture()
    detector.reset_state()
    _last_frame = None
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        current_frame = 0
        seek_var.set(0)
    else:
        cap          = None
        total_frames = 0




def _render_processed(frame):
    """Run the selected pipeline stage on a BGR frame and update the output panel."""
    try:
        in_rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        processed = detector.process_image(in_rgb, view=view_var.get())
        if processed is not None:
            proc_small = _safe_resize(processed, (FRAME_W, FRAME_H))
            if proc_small is not None:
                tk_im = ImageTk.PhotoImage(Image.fromarray(proc_small))
                lbl_proc.imgtk = tk_im
                lbl_proc.configure(image=tk_im)
    except Exception as e:
        print("processing:", e, file=sys.stderr)
        traceback.print_exc()


def _on_view_change():
    proc_header_var.set(f"🛣  {view_var.get()}")
    if not playing and _last_frame is not None:
        _render_processed(_last_frame)


def update_frames():
    global cap, playing, _last_time, _frame_count, _fps_disp, current_frame, _last_frame

    
    try:
        while True:
            msg = status_q.get_nowait()
            if msg == "SAVED_OK":
                messagebox.showinfo("Done", "Video saved successfully.")
            else:
                status_var.set(msg)
    except queue.Empty:
        pass
    try:
        prog = save_progress_q.get_nowait()
        progress_var.set(prog.get("percent", 0))
        progress_text_var.set(prog.get("text", ""))
    except queue.Empty:
        pass

    if not playing:
        root.after(DELAY_MS, update_frames)
        return

    if cap is None or not cap.isOpened():
        try:
            _open_video(video_path)
        except Exception as e:
            status_var.set(f"Open failed: {e}")
            root.after(DELAY_MS, update_frames)
            return

    ret, frame = cap.read()
    if not ret or frame is None:
        _release_capture()
        status_var.set("End of video")
        play_pause_btn.config(text="▶  Play")
        playing = False
        root.after(DELAY_MS, update_frames)
        return

    # update seek bar 
    current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if total_frames > 0 and not _seeking:
        seek_var.set(int(current_frame / total_frames * 1000))

    #  FPS counter 
    _frame_count += 1
    now = time.time()
    dt  = now - _last_time
    if dt >= 1.0:
        _fps_disp    = _frame_count / dt
        _frame_count = 0
        _last_time   = now

    # raw panel 
    raw_small = _safe_resize(frame, (FRAME_W, FRAME_H))
    if raw_small is not None:
        try:
            rgb   = cv2.cvtColor(raw_small, cv2.COLOR_BGR2RGB)
            tk_im = ImageTk.PhotoImage(Image.fromarray(rgb))
            lbl_raw.imgtk = tk_im
            lbl_raw.configure(image=tk_im)
        except Exception as e:
            print("raw panel:", e, file=sys.stderr)

    # processed panel
    _last_frame = frame
    _render_processed(frame)


    fname = os.path.basename(video_path)
    status_var.set(
        f"{fname}   |   {_fps_disp:.1f} fps   |   "
        f"frame {current_frame} / {total_frames}"
    )

    root.after(DELAY_MS, update_frames)




def open_file():
    global video_path
    path = filedialog.askopenfilename(
        title="Select video",
        filetypes=[("MP4", "*.mp4"), ("AVI", "*.avi"), ("All files", "*.*")],
    )
    if not path:
        return
    video_path = path
    _open_video(path)
    status_var.set(f"Loaded  {os.path.basename(video_path)}")
    _do_play()


def toggle_play_pause():
    global playing
    if saving:
        status_var.set("Busy saving — cannot play / pause")
        return
    playing = not playing
    play_pause_btn.config(text="⏸  Pause" if playing else "▶  Play")


def _do_play():
    global playing
    if saving:
        return
    playing = True
    play_pause_btn.config(text="⏸  Pause")




def _on_seek_press(event):
    global _seeking
    _seeking = True


def _on_seek_release(event):
    global _seeking, current_frame
    _seeking = False
    if cap and cap.isOpened() and total_frames > 0:
        target = int(seek_var.get() / 1000 * total_frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        current_frame = target
        detector.reset_state() # clear smoothing so lines don't jump




def save_processed_video():
    global saving, playing
    if saving:
        messagebox.showinfo("Saving", "Already saving — please wait.")
        return
    out_path = filedialog.asksaveasfilename(
        defaultextension=".mp4",
        filetypes=[("MP4", "*.mp4")],
        title="Save processed video as",
    )
    if not out_path:
        return
    if playing:
        playing = False
        play_pause_btn.config(text="▶  Play")
    saving = True
    for btn in (open_btn, play_pause_btn, save_btn):
        btn.config(state="disabled")
    progress_var.set(0)
    progress_text_var.set("Starting…")
    threading.Thread(
        target=_saver_thread,
        args=(video_path, out_path, dict(detector.params)),
        daemon=True,
    ).start()


def _saver_thread(in_path, out_path, export_params):
    saver_detector = LaneDetector(params=export_params)
    try:
        capw = cv2.VideoCapture(in_path)
        if not capw.isOpened():
            status_q.put(f"Failed to open: {in_path}"); _saver_done(); return
        fps_v = capw.get(cv2.CAP_PROP_FPS) or 30.0
        w     = int(capw.get(cv2.CAP_PROP_FRAME_WIDTH))  or FRAME_W
        h     = int(capw.get(cv2.CAP_PROP_FRAME_HEIGHT)) or FRAME_H
        total = int(capw.get(cv2.CAP_PROP_FRAME_COUNT))  or None

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (w, h))
        if not writer.isOpened():
            status_q.put(f"Failed to open writer: {out_path}")
            capw.release(); _saver_done(); return

        idx         = 0
        last_report = time.time()
        while True:
            ret, frame = capw.read()
            if not ret or frame is None:
                break
            try:
                in_rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                processed = saver_detector.process_image(in_rgb)
                if processed is None:
                    out_bgr = frame
                else:
                    arr = processed.astype(frame.dtype) if processed.dtype != frame.dtype else processed
                    out_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    if (out_bgr.shape[1], out_bgr.shape[0]) != (w, h):
                        out_bgr = cv2.resize(out_bgr, (w, h))
                writer.write(out_bgr)
            except Exception as e:
                print("Saver frame error:", e, file=sys.stderr)
                writer.write(frame)
            idx += 1
            if time.time() - last_report > 0.5:
                pct = int(idx / total * 100) if total else 0
                save_progress_q.put({"percent": pct, "text": f"Writing frame {idx}…"})
                last_report = time.time()

        writer.release()
        capw.release()
        status_q.put("SAVED_OK")
    except Exception as e:
        status_q.put(f"Save failed: {e}")
        traceback.print_exc()
    finally:
        _saver_done()


def _saver_done():
    global saving
    saving = False

    def _reenable():
        for btn in (open_btn, play_pause_btn, save_btn):
            btn.config(state="normal")
        progress_var.set(100)
        progress_text_var.set("Complete")

    root.after(0, _reenable)



_PARAM_DEFS = [
    ("canny_low",           "Canny  Low",       10,  250, True),
    ("canny_high",          "Canny  High",       50,  500, True),
    ("hough_threshold",     "Hough  Thresh",      5,  120, True),
    ("hough_min_line_len",  "Min Line Len",      20,  350, True),
    ("hough_max_line_gap",  "Max Line Gap",      10,  350, True),
    ("hough_rho",           "Hough  Rho",         1,    8, True),
    ("blur_kernel",         "Blur Kernel",        1,   21, True),
    ("clahe_clip",          "CLAHE Clip",       0.5,   8.0, False),
    ("smooth_alpha",        "Smooth  α",        0.01, 0.6, False),
]


def _build_settings(parent):
    """Populate (or re-populate) the settings panel."""
    for w in parent.winfo_children():
        w.destroy()

    # pipeline view switcher
    ttk.Label(parent, text="👁  Pipeline View",
              style="SettingsHeader.TLabel").pack(pady=(14, 6))

    view_grid = ttk.Frame(parent, style="Settings.TFrame")
    view_grid.pack(fill="x", padx=12, pady=(0, 4))
    for i, mode in enumerate(VIEW_MODES):
        rb = ttk.Radiobutton(
            view_grid,
            text=mode,
            value=mode,
            variable=view_var,
            command=_on_view_change,
            style="Settings.TRadiobutton",
        )
        rb.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 8), pady=3)

    ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=12, pady=10)

    # settings header
    ttk.Label(parent, text="⚙  Detection Settings",
              style="SettingsHeader.TLabel").pack(pady=(2, 8))

    for key, label, lo, hi, is_int in _PARAM_DEFS:
        row = ttk.Frame(parent, style="Settings.TFrame")
        row.pack(fill="x", padx=12, pady=5)

        ttk.Label(row, text=label, width=15, anchor="w",
                  style="Settings.TLabel").pack(side="left")

        cur  = detector.params[key]
        dvar = tk.DoubleVar(value=float(cur))
        disp_lbl = ttk.Label(row, width=7, anchor="e", style="Settings.TLabel",
                             text=str(cur) if is_int else f"{cur:.3f}")
        disp_lbl.pack(side="right")

        def _make_cb(k, v, intmode, lbl):
            def cb(*_):
                raw = v.get()
                if intmode:
                    val = int(round(raw))
                    if k == "blur_kernel":              # must be odd
                        val = val if val % 2 == 1 else val + 1
                    detector.params[k] = val
                    lbl.config(text=str(val))
                else:
                    val = round(raw, 3)
                    detector.params[k] = val
                    lbl.config(text=f"{val:.3f}")
                if not playing and _last_frame is not None:
                    _render_processed(_last_frame)
            return cb

        scl = ttk.Scale(row, from_=lo, to=hi, orient="horizontal",
                        variable=dvar, length=130,
                        command=_make_cb(key, dvar, is_int, disp_lbl))
        scl.pack(side="left", padx=6)

    # divider
    ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=12, pady=12)

    ttk.Button(parent, text="↺  Reset Defaults",
               command=lambda: _reset_params(parent),
               style="Accent.TButton").pack(padx=12, fill="x")


def _reset_params(parent):
    detector.params.update(_DEFAULT_PARAMS)
    detector.reset_state()
    view_var.set(VIEW_MODES[0])
    proc_header_var.set(f"🛣  {VIEW_MODES[0]}")
    _build_settings(parent)
    if not playing and _last_frame is not None:
        _render_processed(_last_frame)




root = tk.Tk()
root.title("Lane Detection  ·  Enhanced")


BG        = "#1e1e2e"   # base
SURFACE   = "#181825"   # mantle
CRUST     = "#11111b"   # crust
OVERLAY0  = "#6c7086"   # overlay 0
TEXT      = "#cdd6f4"   # text
SUBTEXT1  = "#bac2de"
ACCENT    = "#89b4fa"   # blue
ACCENT2   = "#cba6f7"   # mauve
GREEN     = "#a6e3a1"
YELLOW    = "#f9e2af"
BUTTON_BG = "#313244"   # surface 0


style = ttk.Style(root)
style.theme_use("clam")

style.configure(".",
    background=BG, foreground=TEXT,
    fieldbackground=SURFACE, troughcolor=SURFACE,
    bordercolor=CRUST, darkcolor=CRUST, lightcolor=SURFACE,
    selectbackground=ACCENT, selectforeground=BG,
    font=("Segoe UI", 10),
)
style.configure("TFrame",    background=BG)
style.configure("TLabel",    background=BG,      foreground=TEXT)
style.configure("TSeparator",background=OVERLAY0)

# Buttons
style.configure("TButton",
    background=BUTTON_BG, foreground=TEXT,
    padding=(10, 6), relief="flat", borderwidth=0,
)
style.map("TButton",
    background=[("active", ACCENT), ("pressed", ACCENT2)],
    foreground=[("active", BG),     ("pressed", BG)],
)
style.configure("Accent.TButton",
    background=ACCENT2, foreground=BG,
    padding=(10, 6), relief="flat", borderwidth=0,
    font=("Segoe UI", 10, "bold"),
)
style.map("Accent.TButton",
    background=[("active", ACCENT), ("pressed", GREEN)],
)

# Scale / progressbar
style.configure("TScale",
    background=BG, troughcolor=BUTTON_BG, sliderlength=14,
    sliderrelief="flat", borderwidth=0,
)
style.configure("Horizontal.TProgressbar",
    troughcolor=BUTTON_BG, background=ACCENT,
    borderwidth=0, lightcolor=ACCENT, darkcolor=ACCENT,
)

# Settings panel
style.configure("Settings.TFrame",  background=SURFACE)
style.configure("Settings.TLabel",  background=SURFACE, foreground=SUBTEXT1,
    font=("Segoe UI", 9),
)
style.configure("SettingsHeader.TLabel", background=SURFACE, foreground=ACCENT2,
    font=("Segoe UI", 11, "bold"),
)
style.configure("Settings.TRadiobutton",
    background=SURFACE, foreground=SUBTEXT1,
    font=("Segoe UI", 9),
)
style.map("Settings.TRadiobutton",
    background=[("active", SURFACE)],
    foreground=[("selected", ACCENT), ("active", TEXT)],
)

# Video panel headers
style.configure("PanelHeader.TLabel",
    background=BG, foreground=ACCENT,
    font=("Segoe UI", 10, "bold"),
)

root.configure(bg=BG)

# Panel dimensions: two video panels + settings sidebar + padding
WIN_W = FRAME_W * 2 + 310 + 40
WIN_H = FRAME_H + 200
root.geometry(f"{WIN_W}x{WIN_H}")
root.minsize(WIN_W, WIN_H)


toolbar = ttk.Frame(root)
toolbar.pack(side="top", fill="x", padx=10, pady=(10, 4))

open_btn       = ttk.Button(toolbar, text="📂  Open",   command=open_file)
play_pause_btn = ttk.Button(toolbar, text="▶  Play",    command=toggle_play_pause)
save_btn       = ttk.Button(toolbar, text="💾  Save",   command=save_processed_video)
quit_btn       = ttk.Button(toolbar, text="✕  Quit",    command=root.quit)

open_btn.pack(side="left",  padx=5)
play_pause_btn.pack(side="left",  padx=5)
save_btn.pack(side="left",  padx=5)
quit_btn.pack(side="right", padx=5)


content = ttk.Frame(root)
content.pack(fill="both", expand=True, padx=10, pady=4)

# Left area: video panels + seek bar + status
left_area = ttk.Frame(content)
left_area.pack(side="left", fill="both", expand=True)

panels_row = ttk.Frame(left_area)
panels_row.pack(fill="x")

# Original panel
raw_col = ttk.Frame(panels_row)
raw_col.pack(side="left", padx=(0, 6))
ttk.Label(raw_col, text="⬜  Original", style="PanelHeader.TLabel").pack(anchor="w", pady=(0, 4))
lbl_raw = tk.Label(raw_col, bg="#000000", width=FRAME_W, height=FRAME_H)
lbl_raw.pack()

# Lane detection panel
proc_col = ttk.Frame(panels_row)
proc_col.pack(side="left", padx=(6, 0))
proc_header_var = tk.StringVar(value=f"🛣  {VIEW_MODES[0]}")
ttk.Label(proc_col, textvariable=proc_header_var, style="PanelHeader.TLabel").pack(anchor="w", pady=(0, 4))
lbl_proc = tk.Label(proc_col, bg="#000000", width=FRAME_W, height=FRAME_H)
lbl_proc.pack()


seek_row = ttk.Frame(left_area)
seek_row.pack(fill="x", pady=(8, 2))

ttk.Label(seek_row, text="⏮", foreground=OVERLAY0).pack(side="left")
seek_var = tk.IntVar(value=0)
seek_bar = ttk.Scale(seek_row, from_=0, to=1000, orient="horizontal",
                     variable=seek_var)
seek_bar.pack(side="left", fill="x", expand=True, padx=6)
ttk.Label(seek_row, text="⏭", foreground=OVERLAY0).pack(side="left")

seek_bar.bind("<ButtonPress-1>",   _on_seek_press)
seek_bar.bind("<ButtonRelease-1>", _on_seek_release)


bottom = ttk.Frame(left_area)
bottom.pack(fill="x", pady=(4, 0))

status_var = tk.StringVar(value="Ready")
ttk.Label(bottom, textvariable=status_var,
          foreground=OVERLAY0, font=("Segoe UI", 9)).pack(side="left")

progress_text_var = tk.StringVar(value="")
ttk.Label(bottom, textvariable=progress_text_var,
          foreground=OVERLAY0, font=("Segoe UI", 9)).pack(side="right", padx=6)

progress_var = tk.IntVar(value=0)
ttk.Progressbar(bottom, orient="horizontal", length=200,
                mode="determinate", variable=progress_var).pack(side="right", padx=6)


settings_outer = tk.Frame(content, bg=SURFACE, width=290)
settings_outer.pack(side="right", fill="y", padx=(8, 0))
settings_outer.pack_propagate(False)

# Scrollable interior
_scr_canvas = tk.Canvas(settings_outer, bg=SURFACE, highlightthickness=0, width=270)
_scr_sb     = ttk.Scrollbar(settings_outer, orient="vertical",
                             command=_scr_canvas.yview)
_scr_canvas.configure(yscrollcommand=_scr_sb.set)
_scr_sb.pack(side="right", fill="y")
_scr_canvas.pack(side="left", fill="both", expand=True)

settings_frame = ttk.Frame(_scr_canvas, style="Settings.TFrame")
_scr_canvas.create_window((0, 0), window=settings_frame, anchor="nw")

settings_frame.bind(
    "<Configure>",
    lambda e: _scr_canvas.configure(scrollregion=_scr_canvas.bbox("all")),
)

view_var = tk.StringVar(value=VIEW_MODES[0])
_build_settings(settings_frame)


if os.path.exists(video_path):
    _open_video(video_path)
    status_var.set(f"Ready — loaded {os.path.basename(video_path)}")
else:
    status_var.set("Ready — open a video file to begin")


def _on_close():
    global playing
    playing = False
    _release_capture()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", _on_close)


root.after(DELAY_MS, update_frames)
root.mainloop()