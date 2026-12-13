import cv2
import numpy as np


def make_roi_mask(edges, roi_top_ratio=0.55):
    """
    Trapezoidal ROI: bottom-full-width → narrow top.
    Covers more road area than a single triangle and handles wider lanes.
    roi_top_ratio: vertical fraction where ROI narrows (lower = taller ROI).
    """
    h, w = edges.shape
    mask = np.zeros_like(edges)
    top_y = int(h * roi_top_ratio)

    polygon = np.array([[
        (int(w * 0.05), h),           # bottom-left
        (int(w * 0.95), h),           # bottom-right
        (int(w * 0.65), top_y),       # top-right
        (int(w * 0.35), top_y),       # top-left
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)
    return mask, top_y, h


def fit_lane_line(points_x, points_y, y_top, y_bottom):
    """
    Fit a 1-D polynomial (degree 1) through detected line points and
    extrapolate to [y_top, y_bottom].  Returns (x1,y1,x2,y2) or None.
    """
    if len(points_x) == 0:
        return None
    try:
        poly = np.polyfit(points_y, points_x, 1)   # x = m*y + b
        x_bottom = int(np.polyval(poly, y_bottom))
        x_top    = int(np.polyval(poly, y_top))
        return (x_bottom, y_bottom, x_top, y_top)
    except (np.linalg.LinAlgError, ValueError):
        return None


def detect_lanes(image):
    """
    Robust lane detection:
    1. Gaussian blur → Canny edges
    2. Trapezoidal ROI mask
    3. Probabilistic Hough lines
    4. Slope-based L/R classification
    5. Least-squares line fit + extrapolation to ROI bounds
    6. Semi-transparent overlay onto input image
    Returns the annotated image (same shape/dtype as input).
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ── Pre-processing ────────────────────────────────────────────────────────
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Adaptive Canny thresholds based on image brightness
    median_val = np.median(blur)
    low  = int(max(0,   0.5 * median_val))
    high = int(min(255, 1.5 * median_val))
    edges = cv2.Canny(blur, low, high)

    # ── ROI ───────────────────────────────────────────────────────────────────
    mask, roi_top, roi_bottom = make_roi_mask(edges, roi_top_ratio=0.55)
    masked = cv2.bitwise_and(edges, mask)

    # ── Hough transform ───────────────────────────────────────────────────────
    lines = cv2.HoughLinesP(
        masked,
        rho=1,
        theta=np.pi / 180,
        threshold=30,           # lower threshold → more candidate lines
        minLineLength=40,
        maxLineGap=80
    )

    left_x,  left_y  = [], []
    right_x, right_y = [], []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1

            if abs(dx) < 1:         # near-vertical guard
                continue

            slope = dy / dx

            # Reject nearly-horizontal lines
            if abs(slope) < 0.4:
                continue

            # Left lane: negative slope in image-coord space (top-left to bottom)
            # Right lane: positive slope
            mid_x = (x1 + x2) / 2
            if slope < 0 and mid_x < w * 0.6:
                left_x .extend([x1, x2])
                left_y .extend([y1, y2])
            elif slope > 0 and mid_x > w * 0.4:
                right_x.extend([x1, x2])
                right_y.extend([y1, y2])

    # ── Fit & extrapolate
    left_lane  = fit_lane_line(left_x,  left_y,  roi_top, roi_bottom)
    right_lane = fit_lane_line(right_x, right_y, roi_top, roi_bottom)

    # ── Draw ──
    overlay = image.copy()
    line_img = np.zeros_like(image)

    lane_color  = (0, 220, 0)    # green lanes
    fill_color  = (0, 180, 255)  # orange-ish fill between lanes

    def draw_lane(img, lane, color=(0, 220, 0), thickness=6):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    draw_lane(line_img, left_lane)
    draw_lane(line_img, right_lane)

    # Fill the lane polygon if both lanes are detected
    if left_lane is not None and right_lane is not None:
        lx1, ly1, lx2, ly2 = left_lane
        rx1, ry1, rx2, ry2 = right_lane
        lane_poly = np.array([[
            (lx1, ly1), (lx2, ly2),
            (rx2, ry2), (rx1, ry1)
        ]], dtype=np.int32)
        cv2.fillPoly(line_img, lane_poly, (0, 80, 0))   # dark-green fill

    # Blend: image base + semi-transparent lane overlay
    result = cv2.addWeighted(image, 1.0, line_img, 0.6, 0)

    # ── Status label ─
    status = "Lanes: "
    if left_lane and right_lane:
        status += "Both Detected"
        color_st = (0, 200, 0)
    elif left_lane or right_lane:
        status += "Partial Detection"
        color_st = (0, 165, 255)
    else:
        status += "Not Detected"
        color_st = (0, 0, 220)

    cv2.putText(result, status, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color_st, 2, cv2.LINE_AA)

    return result
