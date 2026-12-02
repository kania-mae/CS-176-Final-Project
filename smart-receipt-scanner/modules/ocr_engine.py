"""OCR engines behind one interface: PaddleOCR (main), EasyOCR (fallback), Tesseract (baseline).

Every engine returns lines shaped like
    {"text": str, "confidence": float 0-1, "box": [[x, y], ...] | None, "engine": str}
so the parser and the UI never care which engine produced them.
"""
import importlib.metadata
import importlib.util
import shutil
import time
from functools import lru_cache

import cv2
import numpy as np

ENGINE_LABELS = {"paddle": "PaddleOCR", "easyocr": "EasyOCR", "tesseract": "Tesseract (baseline)"}
ENGINE_ORDER = ("paddle", "easyocr", "tesseract")


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_engines():
    """Engines whose dependencies are importable right now (cheap check, no model loading)."""
    found = []
    if _has_module("paddleocr") and _has_module("paddle"):
        found.append("paddle")
    if _has_module("easyocr"):
        found.append("easyocr")
    if _has_module("pytesseract") and shutil.which("tesseract"):
        found.append("tesseract")
    return found


def box_bounds(box):
    """(x0, y0, x1, y1) of a polygon."""
    pts = np.asarray(box, dtype=float).reshape(-1, 2)
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


# ----------------------------------------------------------------------------- PaddleOCR
@lru_cache(maxsize=1)
def _load_paddle():
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError("PaddleOCR is not installed in this environment (see README, Installation).") from exc
    try:  # PaddleOCR 3.x API; the default models download on first use
        return PaddleOCR(lang="en", use_doc_orientation_classify=False,
                         use_doc_unwarping=False, use_textline_orientation=False)
    except (TypeError, ValueError):  # older releases reject these keyword arguments
        return PaddleOCR(lang="en")


def _as_list(value):
    return [] if value is None else list(value)


def _parse_paddle_v3(result):
    lines = []
    for page in result or []:
        data = getattr(page, "json", None)
        if callable(data):
            data = data()
        if data is None and isinstance(page, dict):
            data = page
        if isinstance(data, dict) and "res" in data:
            data = data["res"]
        if not isinstance(data, dict):
            continue
        texts = _as_list(data.get("rec_texts"))
        scores = _as_list(data.get("rec_scores"))
        polys = _as_list(data.get("rec_polys") if data.get("rec_polys") is not None else data.get("dt_polys"))
        for i, text in enumerate(texts):
            text = str(text).strip()
            if not text:
                continue
            box = np.asarray(polys[i]).reshape(-1, 2).tolist() if i < len(polys) else None
            lines.append({"text": text, "confidence": float(scores[i]) if i < len(scores) else 0.0,
                          "box": box, "engine": "paddle"})
    return lines


def _run_paddle(image_rgb):
    ocr = _load_paddle()
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)  # PaddleOCR expects cv2-style BGR
    if hasattr(ocr, "predict"):
        return _parse_paddle_v3(ocr.predict(bgr))
    lines = []  # PaddleOCR 2.x
    for page in ocr.ocr(bgr, cls=False) or []:
        for entry in page or []:
            box, (text, score) = entry[0], entry[1]
            lines.append({"text": str(text), "confidence": float(score), "box": box, "engine": "paddle"})
    return lines


# ----------------------------------------------------------------------------- EasyOCR
@lru_cache(maxsize=1)
def _load_easyocr():
    try:
        import easyocr
    except ImportError as exc:
        raise RuntimeError("EasyOCR is not installed (pip install easyocr).") from exc
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def _run_easyocr(image_rgb):
    reader = _load_easyocr()
    return [{"text": str(text).strip(), "confidence": float(conf),
             "box": np.asarray(box).reshape(-1, 2).tolist(), "engine": "easyocr"}
            for box, text, conf in reader.readtext(image_rgb) if str(text).strip()]


# ----------------------------------------------------------------------------- Tesseract
def _run_tesseract(image_rgb):
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("pytesseract is not installed (pip install pytesseract; brew install tesseract).") from exc
    data = pytesseract.image_to_data(image_rgb, config="--oem 3 --psm 6", output_type=pytesseract.Output.DICT)
    grouped = {}
    for i, word in enumerate(data["text"]):
        word = str(word).strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        grouped.setdefault(key, []).append((x, y, x + w, y + h, word, conf))
    lines = []
    for words in grouped.values():
        words.sort(key=lambda t: t[0])
        x0, y0 = min(t[0] for t in words), min(t[1] for t in words)
        x1, y1 = max(t[2] for t in words), max(t[3] for t in words)
        lines.append({"text": " ".join(t[4] for t in words),
                      "confidence": float(np.mean([t[5] for t in words])) / 100.0,
                      "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "engine": "tesseract"})
    return lines


_RUNNERS = {"paddle": _run_paddle, "easyocr": _run_easyocr, "tesseract": _run_tesseract}


def run_ocr(image_rgb: np.ndarray, engine: str = "auto") -> dict:
    """Run OCR. engine='auto' tries PaddleOCR -> EasyOCR -> Tesseract and falls back on failure.

    Returns {"lines": [...], "engine": name, "notes": [...], "seconds": float}.
    Raises RuntimeError if no engine could run (message explains how to fix it).
    """
    if engine != "auto" and engine not in _RUNNERS:
        raise ValueError(f"Unknown OCR engine: {engine!r}")
    order = list(ENGINE_ORDER) if engine == "auto" else [engine]
    available = set(available_engines())
    notes, failures = [], []
    for name in order:
        if name not in available:
            if engine != "auto":
                raise RuntimeError(f"{ENGINE_LABELS[name]} is not available in this environment (see README, Installation).")
            notes.append(f"{ENGINE_LABELS[name]} not installed - skipped.")
            continue
        start = time.perf_counter()
        try:
            lines = _RUNNERS[name](image_rgb)
        except Exception as exc:  # noqa: BLE001 - engine failures must not crash the app
            if engine != "auto":
                raise
            failures.append(f"{ENGINE_LABELS[name]} failed: {exc}")
            notes.append(failures[-1])
            continue
        return {"lines": lines, "engine": name, "notes": notes, "seconds": time.perf_counter() - start}
    detail = " | ".join(notes) if notes else "no engine available"
    raise RuntimeError("No OCR engine could run. " + detail +
                       " Install PaddleOCR (Python 3.10-3.12) or EasyOCR; see README.")


def draw_ocr_boxes(image_rgb: np.ndarray, lines, good=0.85, ok=0.60) -> np.ndarray:
    """Draw OCR boxes coloured by confidence: green >= good, orange >= ok, red below."""
    out = image_rgb.copy()
    thickness = max(1, int(round(max(out.shape[:2]) / 700)))
    for line in lines:
        if not line.get("box"):
            continue
        conf = line["confidence"]
        color = (0, 170, 70) if conf >= good else (240, 140, 0) if conf >= ok else (220, 30, 30)
        pts = np.asarray(line["box"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, color, thickness)
    return out


def engine_info() -> dict:
    """Installed versions - record these in the final report's model section."""
    def version(pkg):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "not installed"
    info = {"opencv": cv2.__version__, "paddleocr": version("paddleocr"), "paddlepaddle": version("paddlepaddle"),
            "easyocr": version("easyocr"), "pytesseract": version("pytesseract")}
    try:
        import pytesseract
        info["tesseract binary"] = str(pytesseract.get_tesseract_version())
    except Exception:  # noqa: BLE001
        info["tesseract binary"] = "not installed"
    return info
