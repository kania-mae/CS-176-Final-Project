"""Image preprocessing configurations used both by the app and the ablation study.

A  raw image
B  perspective-warped only
C  warped + illumination normalisation (background division + CLAHE)
D  warped + adaptive binarisation
"""
import cv2
import numpy as np

from modules.receipt_detection import detect_receipt_corners, four_point_transform

CONFIGS = {
    "A": "A · Raw image",
    "B": "B · Perspective-warped",
    "C": "C · Warped + illumination normalisation",
    "D": "D · Warped + adaptive binarisation",
}


def limit_size(image: np.ndarray, max_side: int = 2000) -> np.ndarray:
    """Downscale very large phone photos so every config runs at a similar scale."""
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def illumination_normalize(gray: np.ndarray) -> np.ndarray:
    """Remove shadows/uneven lighting by dividing out the estimated background.

    A morphological closing erases thin dark text and leaves the paper background;
    dividing the image by it flattens the lighting. CLAHE then boosts local contrast.
    """
    k = max(15, (min(gray.shape[:2]) // 40) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(background, (0, 0), k / 3)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flat)


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    """Gaussian adaptive threshold; block size scales with the image."""
    block = max(15, (min(gray.shape[:2]) // 25) | 1)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12)


def preprocess_receipt(image_rgb: np.ndarray, config: str = "C", corners=None, auto_detect: bool = True):
    """Run one preprocessing configuration.

    corners: optional (4, 2) array to warp with (manual override / cached detection).
    auto_detect: when no corners are given, try to find them automatically.
    Returns (processed_rgb, info dict).
    """
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("The uploaded image is empty.")
    if config not in CONFIGS:
        raise ValueError(f"Unknown preprocessing config: {config!r}")

    info = {"config": config, "label": CONFIGS[config], "warped": False, "corners": None, "note": ""}
    if config == "A":
        info["note"] = "Config A: raw image passed to OCR unchanged (baseline)."
        return image_rgb, info

    if corners is None and auto_detect:
        corners, detect_info = detect_receipt_corners(image_rgb)
        info["note"] = detect_info["note"]
    warped = image_rgb
    if corners is not None:
        warped = four_point_transform(image_rgb, corners)
        info["warped"] = True
        info["corners"] = np.asarray(corners).tolist()
    else:
        info["note"] = (info["note"] + " " if info["note"] else "") + \
            "Using the full frame; adjust the corners manually if OCR looks skewed."

    if config == "B":
        info["note"] = (info["note"] + " Config B: perspective correction only.").strip()
        return warped, info

    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    if config == "C":
        out = illumination_normalize(gray)
        info["note"] = (info["note"] + " Config C: background division + CLAHE.").strip()
    else:
        out = adaptive_binarize(gray)
        info["note"] = (info["note"] + " Config D: adaptive Gaussian threshold.").strip()
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB), info
