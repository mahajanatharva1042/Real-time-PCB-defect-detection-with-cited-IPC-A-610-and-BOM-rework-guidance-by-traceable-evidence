"""Stage-02 adapter helpers, adapted from the SolderSight reference
(see docs/10_SolderSight_Reference.md; the reference code is not vendored here).

Two region-proposal paths feed the same DefectDetection contract:
  1. changed_regions(template, test): diff vs known-good template on an 8x8 grid,
     worst cells first, upscaled 480px crops. Proven lesson from the reference eval:
     whole-board judging fails (0.26-0.44 disposition accuracy); zoomed crops reach
     0.60-0.97. A classifier (YOLO/VLM) still assigns defect_type per crop.
  2. DeepPCB annotations: "x1 y1 x2 y2 code" lines for seeding training/eval detections.

numpy/Pillow are imported lazily: parsing + region->detection mapping stay dependency-free,
so the core RAG still runs with only pydantic installed. See docs/10_SolderSight_Reference.md.
"""
import io, warnings
from dataclasses import dataclass

try:
    from schemas import CV_CLASS_TO_FAMILY, DefectDetection
except ImportError:
    from .schemas import CV_CLASS_TO_FAMILY, DefectDetection

GRID = 8
MIN_DELTA = 5.0      # mean luminance delta; clean JPEG noise ~2.0, real defects >6
MAX_REGIONS = 5
CROP_EDGE = 480

# DeepPCB codes (SolderSight CODE_TO_TYPE): 1 open, 2 short, 3 mousebite, 4 spur,
# 5 copper, 6 pinhole. Two-stage taxonomy (docs/10): raw cv_class is preserved on
# every detection; defect_type = CV_CLASS_TO_FAMILY[cv_class]. All 6 codes map —
# nothing is silently dropped. NOTE: DeepPCB pairs are pre-aligned; real phone
# frames are warped onto the golden board first via align_to_template()
# (ORB + RANSAC homography, below) before this grid diff — see docs/05 §5.
DEEPPCB_CODE_TO_CV_CLASS = {1: "open", 2: "short", 3: "mousebite",
                            4: "spur", 5: "spurious_copper", 6: "pinhole"}


@dataclass(frozen=True)
class Region:
    x1: int
    y1: int
    x2: int
    y2: int
    delta: float = 0.0

    def __post_init__(self):
        if self.x1 < 0 or self.y1 < 0 or self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                f"Region must satisfy 0<=x1<x2, 0<=y1<y2, got "
                f"[{self.x1}, {self.y1}, {self.x2}, {self.y2}]")

    @property
    def bbox(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def _np_pil():
    try:
        import numpy as np
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("vision_adapter image ops need numpy+Pillow: pip install numpy Pillow") from e
    return np, Image


def _gray(data: bytes):
    np, Image = _np_pil()
    return np.asarray(Image.open(io.BytesIO(data)).convert("L"), dtype=np.int16)


def changed_regions(template: bytes, test: bytes, grid: int = GRID,
                    min_delta: float = MIN_DELTA, max_regions: int = MAX_REGIONS) -> list[Region]:
    """Cells differing from the known-good template, worst first (SolderSight pattern)."""
    if grid < 1:
        raise ValueError(f"grid must be >= 1, got {grid}")
    if max_regions < 0:
        raise ValueError(f"max_regions must be >= 0, got {max_regions} (negative slice would silently drop regions)")
    np, Image = _np_pil()
    base, shot = _gray(template), _gray(test)
    if base.shape != shot.shape:
        shot = np.asarray(Image.open(io.BytesIO(test)).convert("L").resize(base.shape[::-1]),
                           dtype=np.int16)
    deltas = np.abs(base - shot)
    h, w = base.shape
    # Cell edges via round(i * n / grid) so remainder strips (image size not divisible
    # by grid) are covered instead of silently dropped; empty cells (grid > size) score 0.
    row_edges = [round(i * h / grid) for i in range(grid + 1)]
    col_edges = [round(i * w / grid) for i in range(grid + 1)]
    scored = []
    for r in range(grid):
        for c in range(grid):
            cell = deltas[row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]]
            d = float(cell.mean()) if cell.size else 0.0
            if d >= min_delta and row_edges[r + 1] > row_edges[r] and col_edges[c + 1] > col_edges[c]:
                scored.append((d, r, c))
    scored.sort(reverse=True)
    return [Region(col_edges[c], row_edges[r], col_edges[c + 1], row_edges[r + 1], round(d, 2))
            for d, r, c in scored][:max_regions]


def grid_regions(test: bytes, grid: int = 2) -> list[Region]:
    """Quadrants fallback when no template exists (e.g. raw phone frame).

    Edges use round(i*n/grid) like changed_regions: remainder strips are covered
    and sub-grid images (smaller than the grid) yield only their non-empty cells
    instead of crashing on zero-width Regions.
    """
    if grid < 1:
        raise ValueError(f"grid must be >= 1, got {grid}")
    shot = _gray(test)
    h, w = shot.shape
    row_edges = [round(i * h / grid) for i in range(grid + 1)]
    col_edges = [round(i * w / grid) for i in range(grid + 1)]
    return [Region(col_edges[c], row_edges[r], col_edges[c + 1], row_edges[r + 1])
            for r in range(grid) for c in range(grid)
            if col_edges[c + 1] > col_edges[c] and row_edges[r + 1] > row_edges[r]]


def crop_box(image_size, region: Region, pad: int = 12) -> tuple[int, int, int, int]:
    """The clamped, padded source box crop_bytes() cuts for a region (for box mapping)."""
    W, H = image_size
    x_lo, x_hi = min(region.x1, region.x2), max(region.x1, region.x2)
    y_lo, y_hi = min(region.y1, region.y2), max(region.y1, region.y2)
    box = (max(0, x_lo - pad), max(0, y_lo - pad),
           min(W, x_hi + pad), min(H, y_hi + pad))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"region {region.bbox} lies fully outside image {W}x{H}; nothing to crop")
    return box


def crop_bytes(test: bytes, region: Region, pad: int = 12, edge: int = CROP_EDGE) -> bytes:
    """Padded region enlarged to `edge`px JPEG — the crop a classifier actually sees."""
    _, Image = _np_pil()
    image = Image.open(io.BytesIO(test))
    box = crop_box(image.size, region, pad)
    buf = io.BytesIO()
    image.crop(box).resize((edge, edge), Image.LANCZOS).convert("RGB").save(
        buf, format="JPEG", quality=92)
    return buf.getvalue()


def align_to_template(test: bytes, template: bytes) -> bytes:
    """Warp a tilted phone frame onto the golden board before grid-diff (docs/05 §5).

    ORB features + Lowe-ratio BF matches + RANSAC homography (OpenCV, lazy-imported).
    Fails soft: too few matches / no homography / no cv2 -> returns the test frame
    unchanged, so callers can always diff (with whatever misalignment remains).
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return test
    def _decode(data: bytes):
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        return arr
    shot, base = _decode(test), _decode(template)
    if shot is None or base is None:
        return test
    orb = cv2.ORB_create(5000)
    kp1, des1 = orb.detectAndCompute(shot, None)
    kp2, des2 = orb.detectAndCompute(base, None)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return test
    try:  # fail-soft contract: any matcher/homography failure returns the raw frame
        good = []
        for pair in cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False).knnMatch(des1, des2, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 10:
            return test
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if matrix is None:
            return test
        warped = cv2.warpPerspective(shot, matrix, (base.shape[1], base.shape[0]))
        ok, buf = cv2.imencode(".jpg", warped)
        return buf.tobytes() if ok else test
    except Exception:
        return test


def parse_annotations(text: str) -> list[dict]:
    """DeepPCB lines 'x1 y1 x2 y2 code' (commas or spaces) -> dicts with bbox + code.

    Malformed lines are skipped with a warning (never silently dropped) so data
    loss is visible to the caller.
    """
    out = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.replace(",", " ").split()
        if len(parts) != 5:
            warnings.warn(f"annotation line {lineno} skipped (expected 5 fields): {line!r}", stacklevel=2)
            continue
        try:
            x1, y1, x2, y2, code = (int(p) for p in parts)
        except ValueError:
            warnings.warn(f"annotation line {lineno} skipped (non-integer fields): {line!r}", stacklevel=2)
            continue
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "code": code})
    return out


def detections_from_regions(regions, board_id: str, defect_type: str, confidence: float,
                            nearest_silkscreen: str | None = None, cv_class: str | None = None,
                            frame_source: str = "template_diff") -> list[DefectDetection]:
    """Region proposals -> contract detections, once a classifier has labelled the crop.
    Pass low classifier confidence through honestly — engine's policy gate holds (<0.5)."""
    dets = []
    for i, r in enumerate(regions):
        try:
            dets.append(DefectDetection(board_id=board_id, defect_type=defect_type, confidence=confidence,
                                        bbox=r.bbox, nearest_silkscreen=nearest_silkscreen, cv_class=cv_class,
                                        frame_source=frame_source))
        except ValueError as e:  # includes pydantic ValidationError
            raise ValueError(f"detections_from_regions: region {i} {r.bbox} invalid: {e}") from e
    return dets


def detections_from_annotations(annotations: list[dict], board_id: str, confidence: float = 1.0,
                                code_map: dict | None = None,
                                family_map: dict | None = None) -> list[DefectDetection]:
    """DeepPCB ground truth -> detections: every known code kept, raw label in cv_class,
    IPC family in defect_type. Unknown codes raise rather than vanish silently."""
    code_map = DEEPPCB_CODE_TO_CV_CLASS if code_map is None else code_map
    family_map = CV_CLASS_TO_FAMILY if family_map is None else family_map
    dets = []
    for a in annotations:
        if a["code"] not in code_map:
            raise ValueError(f"unknown DeepPCB code {a['code']} — extend DEEPPCB_CODE_TO_CV_CLASS, never drop silently")
        cv = code_map[a["code"]]
        if cv not in family_map:
            raise ValueError(f"cv_class {cv!r} (code {a['code']}) has no IPC family mapping "
                             f"— extend CV_CLASS_TO_FAMILY, never drop silently")
        dets.append(DefectDetection(board_id=board_id, defect_type=family_map[cv],
                                    cv_class=cv, confidence=confidence,
                                    bbox=[a["x1"], a["y1"], a["x2"], a["y2"]],
                                    frame_source="deeppcb_annotation"))
    return dets
