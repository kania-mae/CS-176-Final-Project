"""Receipt localisation: Canny edges + contours -> four corners -> perspective warp.

Two independent detectors (edge-based and brightness-based) propose candidate
quadrilaterals; the most "receipt-like" one (large, convex, close to a rectangle)
wins. If nothing convincing is found we return None and the UI offers manual
corner adjustment instead of silently guessing.
"""
import cv2
import numpy as np


def order_points(pts) -> np.ndarray:
    """Return corners ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype="float32",
    )


def four_point_transform(image: np.ndarray, corners) -> np.ndarray:
    """Flatten the quadrilateral given by `corners` into an upright rectangle."""
    rect = order_points(corners)
    tl, tr, br, bl = rect
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    width, height = max(width, 2), max(height, 2)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _quad_from_contour(contour) -> np.ndarray:
    perimeter = cv2.arcLength(contour, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype("float32")
    return cv2.boxPoints(cv2.minAreaRect(cv2.convexHull(contour))).astype("float32")


def detect_receipt_corners(image_rgb: np.ndarray, min_area_ratio: float = 0.15,
                           max_area_ratio: float = 0.97):
    """Find the receipt outline.

    Returns (corners, info). `corners` is a (4, 2) float32 array in the coordinates
    of the input image (ordered TL, TR, BR, BL) or None. `info` explains the result.
    """
    h, w = image_rgb.shape[:2]
    scale = 800.0 / max(h, w) if max(h, w) > 800 else 1.0
    small = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else image_rgb
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detector 1: Canny edges, thickened and closed so the outline becomes one contour.
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    # Detector 2: receipts are usually lighter than the table they lie on (Otsu).
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)

    candidates = []
    for method, mask in (("canny", edges), ("otsu", bright)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            contour_area = cv2.contourArea(contour)
            if not (min_area_ratio <= contour_area / (sh * sw) <= max_area_ratio):
                continue
            quad = order_points(_quad_from_contour(contour))
            quad_area = cv2.contourArea(quad)
            quad_ratio = quad_area / (sh * sw)
            if quad_area <= 0 or not (min_area_ratio <= quad_ratio <= max_area_ratio):
                continue
            rectangularity = min(contour_area / quad_area, quad_area / contour_area)
            candidates.append((quad_ratio * rectangularity, method, quad, quad_ratio))

    if not candidates:
        return None, {"method": None, "area_ratio": None,
                      "note": "No receipt outline found (receipt may fill the frame, or the background is too similar)."}
    _, method, quad, ratio = max(candidates, key=lambda c: c[0])
    return (quad / scale).astype("float32"), {
        "method": method, "area_ratio": round(float(ratio), 3),
        "note": f"Receipt outline found with the {method} detector ({ratio:.0%} of the frame).",
    }


def draw_corners(image_rgb: np.ndarray, corners, color=(0, 200, 90)) -> np.ndarray:
    """Overlay the detected quadrilateral on a copy of the image."""
    out = image_rgb.copy()
    if corners is None:
        return out
    pts = order_points(corners).astype(int)
    thickness = max(2, int(round(max(out.shape[:2]) / 250)))
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, color, thickness)
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), thickness * 3, (255, 80, 0), -1)
    return out
