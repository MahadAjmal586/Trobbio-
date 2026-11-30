"""Page images for the OCR: renders PDFs / reads images one page at a time, and straightens slightly skewed scans.

PP-StructureV3's orientation model only fixes 90/180/270 degree turns. A scan tilted by 1-2 degrees makes the right
end of a text row sit higher than the left, which scrambles the reading order of label/value pairs and table columns,
so every page is deskewed here first (digital PDFs measure 0 degrees and are left untouched).
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED = PDF_EXTS | IMAGE_EXTS


def iter_pages(path: Path, pdf_zoom: float = 2.0) -> Iterator[np.ndarray]:
    """Yield each page as a BGR uint8 array (the format PaddleX uses). PDFs render at `pdf_zoom` x 72 dpi, the same
    as PaddleX's own reader; multi-page TIFFs yield every frame."""
    ext = path.suffix.lower()
    if ext in PDF_EXTS:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(path))
        try:
            for page in doc:
                try:
                    bitmap = page.render(scale=pdf_zoom)
                    img = bitmap.to_numpy()
                    mode = bitmap.mode
                finally:
                    page.close()
                if mode in ("RGB", "RGBA", "RGBX"):  # PDFium renders BGR(x) by default; convert anything else
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if img.shape[-1] == 4 else cv2.COLOR_RGB2BGR)
                elif img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                yield np.ascontiguousarray(img[..., :3])
        finally:
            doc.close()
    elif ext in (".tif", ".tiff"):
        from PIL import Image, ImageSequence

        with Image.open(path) as im:
            for frame in ImageSequence.Iterator(im):
                yield cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read image {path.name}")
        yield img


def estimate_skew(img: np.ndarray, max_angle: float = 5.0) -> float:
    """Angle (degrees, OpenCV sign convention) that makes the text rows horizontal: the rotation that gives the
    sharpest horizontal projection profile. Coarse 0.5 degree search, then 0.05 degree refinement."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    scale = 1000 / max(g.shape)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    if bw.mean() < 0.5:  # (almost) blank page
        return 0.0
    h, w = bw.shape
    centre = (w / 2, h / 2)

    def sharpness(angle: float) -> float:
        rot = cv2.warpAffine(bw, cv2.getRotationMatrix2D(centre, angle, 1), (w, h), flags=cv2.INTER_NEAREST)
        return float(np.sum(np.diff(rot.sum(axis=1, dtype=np.float64)) ** 2))

    coarse = max(np.arange(-max_angle, max_angle + 1e-6, 0.5), key=sharpness)
    return float(max(np.arange(coarse - 0.5, coarse + 0.5 + 1e-6, 0.05), key=sharpness))


def deskew(img: np.ndarray, min_angle: float = 0.3, max_angle: float = 5.0) -> tuple[np.ndarray, float]:
    """Rotate the page straight if it is tilted by more than `min_angle` degrees. Returns (image, angle applied).
    Linear interpolation: on the blurred test scan, cubic and Lanczos turned "III" into "IIl"."""
    angle = estimate_skew(img, max_angle)
    if abs(angle) < min_angle:
        return img, 0.0
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    border = tuple(int(v) for v in np.median(img.reshape(-1, img.shape[-1])[:: 97], axis=0))  # paper colour
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border), round(angle, 2)
