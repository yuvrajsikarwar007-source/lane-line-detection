import numpy as np
import cv2

# ─────────────────────────────────────────────────────────────────────────────
# Tunable parameters — the GUI settings panel writes directly into this dict.
# ─────────────────────────────────────────────────────────────────────────────
params = {
    "canny_low":          50,
    "canny_high":        150,
    "hough_threshold":    30,
    "hough_min_line_len": 80,
    "hough_max_line_gap": 150,
    "hough_rho":           2,
    "blur_kernel":         5,   # must be odd; enforced in GUI
    "clahe_clip":        2.0,
    "smooth_alpha":      0.15,  # EMA weight for new frame (lower = smoother)
}

# ─────────────────────────────────────────────────────────────────────────────
# Temporal smoothing state (polynomial coefficients for x = f(y))
# ─────────────────────────────────────────────────────────────────────────────
_left_fit  = None
_right_fit = None


def reset_state():
    """Call whenever a new video is opened or the user seeks."""
    global _left_fit, _right_fit
    _left_fit  = None
    _right_fit = None


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def _preprocess(image: np.ndarray) -> np.ndarray:
    """
    Return a binary edge image robust to shadows and low light.

    Strategy
    --------
    1. CLAHE on the L channel (Lab colour space) to equalise brightness and
       lift detail from shadowed regions.
    2. White mask  — grayscale ≥ 200 after enhancement.
    3. Yellow mask — HSV with relaxed saturation floor (works in dim light).
    4. Combine, blur, Canny.
    """
    p = params

    # ── 1. CLAHE enhancement ────────────────────────────────────────────────
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(p["clahe_clip"]), tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)

    # ── 2. White mask ───────────────────────────────────────────────────────
    gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
    white_mask = cv2.inRange(gray, 195, 255)

    # ── 3. Yellow mask (broadened hue range for dim/shadow conditions) ──────
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_RGB2HSV)
    yellow_mask = cv2.inRange(hsv,
                              np.array([15,  60,  60], np.uint8),
                              np.array([38, 255, 255], np.uint8))

    # ── 4. Combine and edge-detect ──────────────────────────────────────────
    combined    = cv2.bitwise_or(white_mask, yellow_mask)
    masked_gray = cv2.bitwise_and(gray, combined)

    k = int(p["blur_kernel"])
    k = k if k % 2 == 1 else k + 1      # force odd
    blurred = cv2.GaussianBlur(masked_gray, (k, k), 0)
    edges   = cv2.Canny(blurred, int(p["canny_low"]), int(p["canny_high"]))
    return edges


# ─────────────────────────────────────────────────────────────────────────────
# Region of interest
# ─────────────────────────────────────────────────────────────────────────────

def _roi_vertices(imshape):
    h, w = imshape[:2]
    return [np.array([
        [w // 9,            h],
        [w // 2 - w // 8,  h // 2 + h // 10],
        [w // 2 + w // 8,  h // 2 + h // 10],
        [w - w // 9,        h],
    ], dtype=np.int32)]


def _apply_roi(img, vertices):
    mask  = np.zeros_like(img)
    color = (255,) * img.shape[2] if len(img.shape) > 2 else 255
    cv2.fillPoly(mask, vertices, color)
    return cv2.bitwise_and(img, mask)


# ─────────────────────────────────────────────────────────────────────────────
# Lane pixel extraction from Hough lines
# ─────────────────────────────────────────────────────────────────────────────

def _lane_points(lines):
    """
    Separate Hough line segments into left / right groups.
    Returns two lists of (x, y) tuples.
    """
    left_pts  = []
    right_pts = []
    if lines is None:
        return left_pts, right_pts

    for line in lines:
        for x1, y1, x2, y2 in line:
            dx = x2 - x1
            if abs(dx) < 1e-6:
                continue
            slope = (y2 - y1) / dx
            if abs(slope) < 0.4:        # discard near-horizontal noise
                continue
            if slope < 0:               # negative slope → left lane
                left_pts.extend([(x1, y1), (x2, y2)])
            else:                       # positive slope → right lane
                right_pts.extend([(x1, y1), (x2, y2)])

    return left_pts, right_pts


# ─────────────────────────────────────────────────────────────────────────────
# Polynomial fitting with EMA temporal smoothing
# ─────────────────────────────────────────────────────────────────────────────

def _fit_poly(pts, prev_fit):
    """
    Fit a 2nd-degree polynomial  x = A·y² + B·y + C  to lane points.
    Blends with the previous frame's fit via EMA for temporal stability.
    Returns the new fit array, or prev_fit if not enough data.
    """
    if len(pts) < 4:
        return prev_fit
    arr = np.array(pts)
    xs, ys = arr[:, 0], arr[:, 1]
    try:
        fit = np.polyfit(ys, xs, 2)
    except np.linalg.LinAlgError:
        return prev_fit

    if prev_fit is None:
        return fit
    α = float(params["smooth_alpha"])
    return (1.0 - α) * prev_fit + α * fit


# ─────────────────────────────────────────────────────────────────────────────
# Curvature and offset
# ─────────────────────────────────────────────────────────────────────────────

def _curvature_px(fit, y_eval):
    """Radius of curvature in pixels at row y_eval."""
    A, B = fit[0], fit[1]
    denom = abs(2.0 * A)
    if denom < 1e-8:
        return float("inf")
    numer = (1.0 + (2.0 * A * y_eval + B) ** 2) ** 1.5
    return numer / denom


def _lane_offset_px(left_fit, right_fit, imshape):
    """
    Horizontal distance (px) between image centre and lane centre.
    Negative → vehicle left of centre.
    """
    h, w = imshape[:2]
    y = float(h)
    lx = left_fit[0]*y**2  + left_fit[1]*y  + left_fit[2]
    rx = right_fit[0]*y**2 + right_fit[1]*y  + right_fit[2]
    return (lx + rx) / 2.0 - w / 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────────────────────

def _poly_pts(fit, y_start, y_end, n=60):
    """Return an (n, 1, 2) int32 array suitable for cv2.polylines."""
    ys = np.linspace(y_start, y_end, n).astype(np.float64)
    xs = fit[0]*ys**2 + fit[1]*ys + fit[2]
    return np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)


def _draw_overlay(image: np.ndarray, left_fit, right_fit) -> np.ndarray:
    """
    Overlay:
      • Translucent green filled lane polygon
      • Left lane line (warm orange)
      • Right lane line (cool blue)
      • HUD: curvature radius + lateral offset
    """
    h, w = image.shape[:2]
    y_top = h // 2 + h // 10
    y_bot = h

    ys    = np.linspace(y_top, y_bot, 60).astype(np.float64)
    lxs   = (left_fit[0]*ys**2  + left_fit[1]*ys  + left_fit[2]).astype(np.int32)
    rxs   = (right_fit[0]*ys**2 + right_fit[1]*ys + right_fit[2]).astype(np.int32)
    left_pts  = np.stack([lxs, ys.astype(np.int32)], axis=1)
    right_pts = np.stack([rxs, ys.astype(np.int32)], axis=1)[::-1]
    poly_pts  = np.vstack([left_pts, right_pts]).reshape(-1, 1, 2)

    # ── filled lane polygon ──────────────────────────────────────────────────
    overlay = image.copy()
    cv2.fillPoly(overlay, [poly_pts], (0, 210, 90))
    image = cv2.addWeighted(overlay, 0.22, image, 0.78, 0)

    # ── lane boundary lines ──────────────────────────────────────────────────
    line_layer = np.zeros_like(image)
    cv2.polylines(line_layer, [_poly_pts(left_fit,  y_top, y_bot)],
                  False, (255, 130, 0), 8, cv2.LINE_AA)
    cv2.polylines(line_layer, [_poly_pts(right_fit, y_top, y_bot)],
                  False, (0, 140, 255), 8, cv2.LINE_AA)
    image = cv2.addWeighted(image, 1.0, line_layer, 1.0, 0)

    # ── curvature & offset ───────────────────────────────────────────────────
    y_mid     = (y_top + y_bot) // 2
    curv_l    = _curvature_px(left_fit,  y_mid)
    curv_r    = _curvature_px(right_fit, y_mid)
    curv_px   = (curv_l + curv_r) / 2.0
    offset_px = _lane_offset_px(left_fit, right_fit, image.shape)

    # Convert pixels → metres  (assume lane width ≈ 700 px = 3.7 m)
    px_per_m  = 700.0 / 3.7
    curv_m    = curv_px  / px_per_m
    offset_m  = offset_px / px_per_m
    side      = "L" if offset_px < 0 else "R"

    hud = [
        f"Curve radius : {min(curv_m, 9999):.0f} m",
        f"Lane offset  : {abs(offset_m):.2f} m {side}",
    ]

    font = cv2.FONT_HERSHEY_DUPLEX
    for i, txt in enumerate(hud):
        y = 38 + i * 36
        cv2.putText(image, txt, (16, y), font, 0.72, (0, 0, 0),   4, cv2.LINE_AA)
        cv2.putText(image, txt, (16, y), font, 0.72, (240, 240, 80), 1, cv2.LINE_AA)

    return image


# ─────────────────────────────────────────────────────────────────────────────
# Public entry-point
# ─────────────────────────────────────────────────────────────────────────────

def process_image(image: np.ndarray) -> np.ndarray:
    """
    Parameters
    ----------
    image : np.ndarray  — RGB, uint8

    Returns
    -------
    np.ndarray  — RGB, uint8  with lane overlay drawn on top.
                  Falls back to the original frame if detection fails.
    """
    global _left_fit, _right_fit
    p = params

    edges = _preprocess(image)
    roi   = _apply_roi(edges, _roi_vertices(image.shape))

    lines = cv2.HoughLinesP(
        roi,
        rho=int(p["hough_rho"]),
        theta=np.pi / 180,
        threshold=int(p["hough_threshold"]),
        lines=np.array([]),
        minLineLength=int(p["hough_min_line_len"]),
        maxLineGap=int(p["hough_max_line_gap"]),
    )

    left_pts, right_pts = _lane_points(lines)
    _left_fit  = _fit_poly(left_pts,  _left_fit)
    _right_fit = _fit_poly(right_pts, _right_fit)

    if _left_fit is None or _right_fit is None:
        return image   # not enough data yet — return unmodified

    return _draw_overlay(image.copy(), _left_fit, _right_fit)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point (unchanged from original, kept for compatibility)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, traceback, time

    INPUT  = "input1.mp4"
    OUTPUT = "processed_output1.mp4"

    try:
        from moviepy.editor import VideoFileClip
    except Exception:
        VideoFileClip = None

    def opencv_process(in_path, out_path):
        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            print(f"ERROR: cannot open {in_path}")
            return 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 640
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            print(f"ERROR: cannot open writer for {out_path}"); cap.release(); return 1
        idx = 0; t0 = time.time()
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = process_image(rgb)
            out_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR) if result is not None else frame
            if (out_bgr.shape[1], out_bgr.shape[0]) != (w, h):
                out_bgr = cv2.resize(out_bgr, (w, h))
            writer.write(out_bgr); idx += 1
            if idx % 100 == 0:
                print(f"frames written: {idx}")
        writer.release(); cap.release()
        print(f"Done. frames={idx}, time={time.time()-t0:.1f}s")
        return 0

    try:
        if VideoFileClip is not None:
            clip = VideoFileClip(INPUT)
            if hasattr(clip, "fl_image"):
                clip.fl_image(process_image).write_videofile(OUTPUT, audio=False, codec="libx264")
            else:
                opencv_process(INPUT, OUTPUT)
        else:
            opencv_process(INPUT, OUTPUT)
    except Exception as e:
        print("Pipeline error:", e); traceback.print_exc()
        opencv_process(INPUT, OUTPUT)