"""Image-based input (Stage 02): photo bytes -> list[DefectDetection] -> board report.

Replaces hand-written JSON detections: a phone/board photo goes in, crops are
proposed (template-diff when a golden template exists, else quadrant grid),
each crop is labelled by a pluggable classifier, optional OCR tokens are
attached by nearest-token lookup, and results feed BoardInspector unchanged.

Classifier protocol: callable(crop_jpeg_bytes, Region) -> CropLabel.
  - label.defect_type=None means "not a defect we report" -> region skipped.
  - label.cv_class is the raw detector label; defect_type is resolved through
    CV_CLASS_TO_FAMILY, so DeepPCB/YOLO26 labels need no adapter changes here.
YoloCropClassifier wraps any Ultralytics YOLO weights (e.g. the researched
ParsaVictor solder model) lazily — ultralytics is NOT a core dependency.
"""
import io, logging, re, sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)
try:
    from schemas import CV_CLASS_TO_FAMILY, DefectDetection
    from vision_adapter import (CROP_EDGE, Region, align_to_template, changed_regions,
                                crop_box, crop_bytes, grid_regions)
except ImportError:
    from .schemas import CV_CLASS_TO_FAMILY, DefectDetection
    from .vision_adapter import (CROP_EDGE, Region, align_to_template, changed_regions,
                                 crop_box, crop_bytes, grid_regions)

_DESIGNATOR_RE = re.compile(r"^[A-Z]{1,3}[0-9]+$")


@dataclass
class CropLabel:
    defect_type: str | None = None   # canonical family, or None = skip region
    cv_class: str | None = None      # raw detector label (preserved on the detection)
    confidence: float = 0.0
    severity: str | None = None
    box: tuple[float, float, float, float] | None = None  # tight xyxy in crop px (or full-frame px in detect_full)


def _read_bytes(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    raise TypeError(f"image/template must be bytes or a file path, got {type(source).__name__}")


def nearest_designator(tokens, region) -> str | None:
    """Nearest OCR token (text, bbox) matching a designator pattern to the region centre.
    Accepts a Region or a raw [x1,y1,x2,y2] bbox."""
    if not tokens:
        return None
    if hasattr(region, "x1"):
        cx, cy = (region.x1 + region.x2) / 2, (region.y1 + region.y2) / 2
    else:
        cx, cy = (float(region[0]) + float(region[2])) / 2, (float(region[1]) + float(region[3])) / 2
    best, best_d = None, float("inf")
    for text, bbox in tokens:
        t = str(text).upper().strip()
        if not _DESIGNATOR_RE.match(t):
            continue
        try:
            if len(bbox) < 4:
                continue
            d = abs((float(bbox[0]) + float(bbox[2])) / 2 - cx) + abs((float(bbox[1]) + float(bbox[3])) / 2 - cy)
        except (TypeError, ValueError, IndexError):
            continue  # malformed OCR token: skip it, never crash the whole image
        if d < best_d:
            best, best_d = t, d
    return best


def _image_size(data: bytes) -> tuple[int, int]:
    from PIL import Image
    return Image.open(io.BytesIO(data)).size


def _tight_bbox(label_box, region: Region, img_size) -> list[int]:
    """Map a tight box in resized-crop px back to full-image px (fallback: region bbox)."""
    try:
        box = crop_box(img_size, region)
        sx, sy = (box[2] - box[0]) / CROP_EDGE, (box[3] - box[1]) / CROP_EDGE
        W, H = img_size
        x1 = min(W, max(0, round(box[0] + float(label_box[0]) * sx)))
        y1 = min(H, max(0, round(box[1] + float(label_box[1]) * sy)))
        x2 = min(W, max(0, round(box[0] + float(label_box[2]) * sx)))
        y2 = min(H, max(0, round(box[1] + float(label_box[3]) * sy)))
        return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else region.bbox
    except Exception:
        return region.bbox


def _label_to_detection(board_id, label: CropLabel, bbox, tokens, frame_source):
    if label.defect_type is None:
        return None
    family = CV_CLASS_TO_FAMILY.get(label.cv_class or label.defect_type, label.defect_type)
    if family not in ("solder_bridge", "missing_component", "hairline_scratch"):
        logger.warning("skipping label %r: no IPC family for it", label)
        return None  # raw label we have no IPC family for: skip, never guess (logged, not silent)
    return DefectDetection(board_id=board_id, defect_type=family, cv_class=label.cv_class,
                           confidence=label.confidence, bbox=bbox, severity=label.severity,
                           nearest_silkscreen=nearest_designator(tokens, bbox),
                           frame_source=frame_source)


_SCHEMA_DESIGNATOR_RE = re.compile(r"^[A-Z]{1,3}[0-9]{1,4}[A-Z]?$")


def parse_crop_spec(spec, image_size: tuple[int, int]):
    """Crop spec -> (name|None, Region, designator|None).

    Forms: "x1,y1,x2,y2" (px), "name:x1,y1,x2,y2", fractions if all values <=1.0
    ("U2:0.59,0.34,0.79,0.72"), or dict {"name":..., "box":[...], "designator":"U2"}.
    Coordinates are clamped to the image; degenerate boxes raise ValueError.
    """
    name = designator = None
    if isinstance(spec, dict):
        name = spec.get("name")
        designator = spec.get("designator")
        raw = spec.get("box")
    else:
        s = str(spec).strip()
        if ":" in s:
            name, s = s.split(":", 1)
            name = name.strip() or None
        raw = s
    try:
        vals = [float(v) for v in raw] if isinstance(raw, (list, tuple)) else \
            [float(v) for v in str(raw).replace(",", " ").split()]
    except (TypeError, ValueError) as e:
        raise ValueError(f"invalid crop spec {spec!r}: expected 4 numbers: {e}") from e
    if len(vals) != 4:
        raise ValueError(f"invalid crop spec {spec!r}: expected 4 coordinates, got {len(vals)}")
    W, H = image_size
    if max(vals) <= 1.0:
        vals = [vals[0] * W, vals[1] * H, vals[2] * W, vals[3] * H]
    x1, y1 = min(W, max(0, round(vals[0]))), min(H, max(0, round(vals[1])))
    x2, y2 = min(W, max(0, round(vals[2]))), min(H, max(0, round(vals[3])))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid crop spec {spec!r}: degenerate/empty box after clamping to {image_size}")
    if designator is None and name and _SCHEMA_DESIGNATOR_RE.match(str(name).strip().upper()):
        designator = str(name).strip().upper()
    elif designator is not None:
        designator = str(designator).strip().upper()
        if not _SCHEMA_DESIGNATOR_RE.match(designator):
            designator = None
    return name, Region(x1, y1, x2, y2), designator


def detections_from_crops(image, board_id: str, crops, *, classifier=None,
                          assumed_defect_type: str | None = None, assumed_confidence: float = 0.9,
                          assumed_severity: str | None = None, ocr=None) -> list[DefectDetection]:
    """Inspect specific areas only: each crop is classified at zoom level, tight box
    mapped back to full-image px, zone designator attached when the crop names one."""
    if classifier is None and assumed_defect_type is None:
        raise ValueError("detections_from_crops needs a classifier= callable or assumed_defect_type=")
    if assumed_defect_type is not None:
        if CV_CLASS_TO_FAMILY.get(assumed_defect_type, assumed_defect_type) not in (
                "solder_bridge", "missing_component", "hairline_scratch"):
            raise ValueError(f"assumed_defect_type {assumed_defect_type!r} is not a known defect family/cv_class")
        if assumed_severity not in (None, "cosmetic", "minor", "major", "critical"):
            raise ValueError(f"assumed_severity {assumed_severity!r} invalid")
    img = _read_bytes(image)
    try:
        size = _image_size(img)
        parsed = [parse_crop_spec(c, size) for c in crops]
    except FileNotFoundError:
        raise
    except Exception as e:
        raise ValueError(f"could not read image/crop spec: {type(e).__name__}: {e}") from e
    tokens = None
    if ocr is not None:
        try:
            tokens = ocr(img)
        except Exception as e:
            logger.warning("OCR failed (%s: %s); continuing without silkscreen labels", type(e).__name__, e)
    dets = []
    for name, region, designator in parsed:
        try:
            if classifier is not None:
                label = classifier(crop_bytes(img, region), region)
            else:
                label = CropLabel(defect_type=assumed_defect_type, cv_class=assumed_defect_type,
                                  confidence=assumed_confidence, severity=assumed_severity)
            bbox = _tight_bbox(label.box, region, size) if label.box else region.bbox
            det = _label_to_detection(board_id, label, bbox, tokens,
                                      f"crop:{name}" if name else "crop")
            if det is not None and designator:
                det = det.model_copy(update={"nearest_silkscreen": designator})
            if det is not None:
                dets.append(det)
        except Exception as e:  # per-crop isolation, same as quadrant mode
            logger.warning("crop %r classification failed (%s: %s); crop skipped",
                           name or region.bbox, type(e).__name__, e)
            continue
    return dets


def detections_from_image(image, board_id: str, *, template=None, classifier=None,
                          assumed_defect_type: str | None = None, assumed_confidence: float = 0.9,
                          assumed_severity: str | None = None, ocr=None, full_frame: bool = False,
                          frame_source: str = "image_input") -> list[DefectDetection]:
    """Photo (bytes or path) -> detections. Template-diff if template given, else quadrants.

    full_frame=True (weights mode, no template): run classifier.detect_full() on the whole
    photo — every instance with its tight box, instead of top-1 per quadrant crop.
    ocr: optional callable(image_bytes) -> [(text, bbox), ...]; nearest designator token
    to each detection becomes nearest_silkscreen (CPL mapper can refine it downstream).
    """
    if assumed_defect_type is not None:
        # Fail fast on caller typo: silently yielding [] would read as a clean board.
        if CV_CLASS_TO_FAMILY.get(assumed_defect_type, assumed_defect_type) not in (
                "solder_bridge", "missing_component", "hairline_scratch"):
            raise ValueError(f"assumed_defect_type {assumed_defect_type!r} is not a known defect family/cv_class")
        if assumed_severity not in (None, "cosmetic", "minor", "major", "critical"):
            raise ValueError(f"assumed_severity {assumed_severity!r} invalid")
    img = _read_bytes(image)
    if full_frame:
        if template is not None:
            raise ValueError("full_frame=True cannot combine with template= (choose full-frame detection or template-diff crops)")
        if classifier is None or not hasattr(classifier, "detect_full"):
            raise ValueError("full_frame=True requires a classifier with detect_full() (see YoloCropClassifier)")
        tokens = None
        if ocr is not None:
            try:
                tokens = ocr(img)
            except Exception as e:
                logger.warning("OCR failed (%s: %s); continuing without silkscreen labels", type(e).__name__, e)
        dets = []
        for label in classifier.detect_full(img):
            if label.box is None or len(label.box) < 4:
                logger.warning("full-frame label without box skipped: %r", label)
                continue
            bbox = [int(round(float(v))) for v in label.box[:4]]
            try:
                det = _label_to_detection(board_id, label, bbox, tokens, frame_source)
            except Exception as e:
                logger.warning("full-frame label %r rejected (%s: %s)", label, type(e).__name__, e)
                continue
            if det is not None:
                dets.append(det)
        return dets
    try:
        if template is not None:
            tpl = _read_bytes(template)
            aligned = align_to_template(img, tpl)
            regions = changed_regions(tpl, aligned)
            work = aligned
        else:
            regions, work = grid_regions(img, grid=2), img
    except FileNotFoundError:
        raise
    except Exception as e:  # PIL UnidentifiedImageError (a SyntaxError!) etc. -> clear contract error
        raise ValueError(f"could not read image/template (corrupt or unsupported format): {type(e).__name__}: {e}") from e
    tokens = None
    if ocr is not None:
        try:
            tokens = ocr(img)
        except Exception as e:  # OCR down must not lose the board: detections proceed unlabeled
            logger.warning("OCR failed (%s: %s); continuing without silkscreen labels", type(e).__name__, e)
    if classifier is None and assumed_defect_type is None:
        raise ValueError("detections_from_image needs a classifier= callable "
                         "(see YoloCropClassifier) or assumed_defect_type=")
    dets = []
    for region in regions:
        try:
            if classifier is not None:
                label = classifier(crop_bytes(work, region), region)
            else:
                label = CropLabel(defect_type=assumed_defect_type, cv_class=assumed_defect_type,
                                  confidence=assumed_confidence, severity=assumed_severity)
            bbox = _tight_bbox(label.box, region, _image_size(work)) if label.box else region.bbox
            det = _label_to_detection(board_id, label, bbox, tokens, frame_source)
            if det is not None:
                dets.append(det)
        except Exception as e:  # incl. pydantic ValidationError from a bad classifier label
            # Per-crop isolation (SolderSight pattern): one bad crop/classifier failure
            # must not lose the rest of the board — logged loudly, region skipped.
            logger.warning("crop classification failed for region %s (%s: %s); region skipped",
                           region.bbox, type(e).__name__, e)
            continue
    return dets


class YoloCropClassifier:
    """Crop classifier backed by Ultralytics YOLO weights (lazy import).

    model: pre-loaded YOLO object (for tests) or weights path/str for hf_hub_download
    output / local .pt. Returns the top detection per crop mapped via CV_CLASS_TO_FAMILY;
    classes outside the family map yield defect_type=None (region skipped).
    """

    def __init__(self, weights=None, model=None, conf: float = 0.25):
        self.conf = conf
        if model is not None:
            self.model = model
        elif weights:
            try:
                from ultralytics import YOLO
            except ImportError as e:
                raise ImportError("YoloCropClassifier needs ultralytics: pip install ultralytics") from e
            self.model = YOLO(str(weights))
        else:
            raise ValueError("YoloCropClassifier needs weights= or model=")

    def _labels_from_boxes(self, boxes) -> list[CropLabel]:
        if boxes is None or len(boxes) == 0:
            return []
        def _list(v):
            return v.tolist() if hasattr(v, "tolist") else list(v)
        confs, classes = _list(boxes.conf), _list(boxes.cls)
        xyxys = _list(boxes.xyxy) if getattr(boxes, "xyxy", None) is not None else [None] * len(confs)
        names = self.model.names  # dict[int,str] in ultralytics, list in some wrappers
        out = []
        for i in range(len(confs)):
            cls_id = int(classes[i])
            name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else (
                names[cls_id] if 0 <= cls_id < len(names) else str(cls_id))
            box = tuple(float(v) for v in xyxys[i][:4]) if xyxys[i] is not None else None
            out.append(CropLabel(defect_type=CV_CLASS_TO_FAMILY.get(name), cv_class=name,
                                 confidence=float(confs[i]), box=box))
        return out

    def __call__(self, crop: bytes, region: Region) -> CropLabel:
        from PIL import Image
        results = self.model.predict(Image.open(io.BytesIO(crop)), conf=self.conf, verbose=False)
        labels = self._labels_from_boxes(results[0].boxes)
        return max(labels, key=lambda l: l.confidence) if labels else CropLabel()

    def detect_full(self, image: bytes) -> list[CropLabel]:
        """All detections on the whole photo, each with its tight full-frame box."""
        from PIL import Image
        results = self.model.predict(Image.open(io.BytesIO(image)), conf=self.conf, verbose=False)
        return self._labels_from_boxes(results[0].boxes)


def inspect_image(image, board_id: str, inspector, **kwargs):
    """Photo -> detections -> BoardDiagnosisReport (board_serial via kwargs pop).
    crops=[...] inspects only those areas (see detections_from_crops)."""
    board_serial = kwargs.pop("board_serial", None)
    crops = kwargs.pop("crops", None)
    if crops:
        if kwargs.get("template") is not None or kwargs.get("full_frame"):
            raise ValueError("crops= cannot combine with template=/full_frame=")
        dets = detections_from_crops(image, board_id, crops,
                                     classifier=kwargs.get("classifier"),
                                     assumed_defect_type=kwargs.get("assumed_defect_type"),
                                     assumed_confidence=kwargs.get("assumed_confidence", 0.9),
                                     assumed_severity=kwargs.get("assumed_severity"),
                                     ocr=kwargs.get("ocr"))
    else:
        dets = detections_from_image(image, board_id, **kwargs)
    return inspector.inspect_board(board_id, dets, board_serial=board_serial)


def make_ocr():
    """OCR callable (image_bytes -> [(text, [x1,y1,x2,y2])]) via PaddleOCR or EasyOCR if installed."""
    try:
        from paddleocr import PaddleOCR
        engine = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
        def _paddle(img: bytes):
            out = []
            for page in (engine.ocr(img) or []):
                for line in (page or []):
                    pts, (text, _conf) = line[0], line[1]
                    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                    out.append((text, [min(xs), min(ys), max(xs), max(ys)]))
            return out
        return _paddle
    except ImportError:
        pass
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        def _easy(img: bytes):
            return [(text, [min(p[0] for p in pts), min(p[1] for p in pts),
                            max(p[0] for p in pts), max(p[1] for p in pts)])
                    for pts, text, _conf in reader.readtext(img)]
        return _easy
    except ImportError as e:
        raise ImportError("OCR needs an engine: pip install paddleocr  (or: pip install easyocr)") from e


def main(argv=None) -> int:
    import argparse, json
    from .indexer import PCBKnowledgeIndexer
    from .retriever import PCBContextRetriever
    from .engine import PCBRagEngine
    from .sample_kb import SAMPLE_DOCS
    from .triage import BoardInspector
    ap = argparse.ArgumentParser(description="Inspect a PCB photo: image -> detections -> board report JSON.")
    ap.add_argument("image", help="board photo (jpg/png)")
    ap.add_argument("--board-id", required=True)
    ap.add_argument("--template", default=None, help="golden known-good photo for template-diff")
    ap.add_argument("--assume-defect-type", default=None,
                    help="label every changed region as this family (demo when no classifier weights)")
    ap.add_argument("--weights", default=None, help="YOLO weights .pt used as crop classifier")
    ap.add_argument("--crop", action="append", dest="crops", default=None,
                    help="inspect only this area at zoom level; repeatable. Format: [name:]x1,y1,x2,y2 "
                         "(px, or 0..1 fractions). E.g. --crop U2:0.59,0.34,0.79,0.72")
    ap.add_argument("--ocr", action="store_true", help="attach nearest silkscreen designator via OCR (paddleocr/easyocr if installed)")
    ap.add_argument("--bom", action="append", dest="boms", default=None,
                    help="BOM CSV(s) to ingest into the KB for this board (repeatable)")
    ap.add_argument("--cpl", default=None, help="pick-and-place CSV for spatial designator mapping")
    ap.add_argument("--serial", default=None)
    args = ap.parse_args(argv)
    try:
        classifier = YoloCropClassifier(weights=args.weights) if args.weights else None
        idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
        if args.boms:
            from .ingest import docs_from_bom_csv
            for bom_path in args.boms:
                idx.ingest_documents(docs_from_bom_csv(bom_path, args.board_id))
        eng = PCBRagEngine(PCBContextRetriever(idx.collection))
        mappers = {}
        if args.cpl:
            from .ingest import ingest_cpl_csv
            from .schemas import BoardGeometry, ComponentPlacement
            from .spatial_bom import SpatialBOMMapper
            from PIL import Image
            w, h = Image.open(args.image).size
            geom = BoardGeometry(board_id=args.board_id, image_width_px=w, image_height_px=h,
                                 board_width_mm=w / 12.8, board_height_mm=h / 12.8)  # ~80dpi placeholder scale
            mappers[args.board_id] = SpatialBOMMapper(
                geom, [ComponentPlacement(**p) for p in ingest_cpl_csv(args.cpl, args.board_id)])
        inspector = BoardInspector(eng, spatial_mappers=mappers)
        report = inspect_image(args.image, args.board_id, inspector, template=args.template,
                               classifier=classifier, assumed_defect_type=args.assume_defect_type,
                               ocr=make_ocr() if args.ocr else None, crops=args.crops,
                               full_frame=bool(args.weights and not args.template and not args.crops),
                               board_serial=args.serial)
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as e:  # clean CLI errors, never a raw traceback for bad input
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
