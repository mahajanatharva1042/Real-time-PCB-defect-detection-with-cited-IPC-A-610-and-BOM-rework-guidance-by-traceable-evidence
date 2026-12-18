"""Board triage orchestrator: many detections -> one board-level diagnosis.

Pipeline per board: IoU NMS dedup -> spatial BOM enrichment -> within-board
RAG cache -> per-defect PCBRagEngine.diagnose() -> worst-case disposition
rollup (scrap > hold > rework > pass) -> safe-ordered rework plan -> SPC log.
Single-defect contract (engine.diagnose) is unchanged.
"""
import logging, time, uuid

logger = logging.getLogger(__name__)
try:
    from schemas import (DISPOSITION_PRIORITY, VERDICT_TO_DISPOSITION, BoardDiagnosisReport,
                         DefectDetection, DefectFinding)
except ImportError:
    from .schemas import (DISPOSITION_PRIORITY, VERDICT_TO_DISPOSITION, BoardDiagnosisReport,
                          DefectDetection, DefectFinding)

# Safe bench order: clear shorts before reflowing/powering, check opens, replace parts, cosmetic last
REWORK_STAGE_ORDER = {"solder_bridge": 1, "hairline_scratch": 2, "missing_component": 3}


def bbox_iou(a: list[int], b: list[int]) -> float:
    if len(a) < 4 or len(b) < 4:
        raise ValueError(f"bbox_iou needs [x1,y1,x2,y2] boxes, got {a!r} and {b!r}")
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def nms_detections(detections: list[DefectDetection], iou_threshold: float = 0.45
                   ) -> list[tuple[DefectDetection, int]]:
    """Class-aware IoU NMS returning [(kept_detection, merged_count), ...].

    Class = (IPC family, raw cv_class): distinct raw classes mapping to the same
    family (e.g. DeepPCB 'short' vs 'spur') are NOT merged — merging them would
    silently drop a defect and corrupt per-class counts."""
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be within [0, 1], got {iou_threshold}")
    ordered = sorted(detections or [], key=lambda d: d.confidence, reverse=True)
    kept: list[tuple[DefectDetection, int]] = []
    for det in ordered:
        merged = False
        for idx, (k_det, count) in enumerate(kept):
            if (k_det.defect_type == det.defect_type and k_det.cv_class == det.cv_class
                    and bbox_iou(k_det.bbox, det.bbox) >= iou_threshold):
                kept[idx] = (k_det, count + 1)
                merged = True
                break
        if not merged:
            kept.append((det, 1))
    return kept


class BoardInspector:
    """Orchestrates spatial mapping, NMS, RAG diagnosis, SPC logging, and board rollup."""

    def __init__(self, engine, spatial_mappers: dict | None = None, spc_tracker=None,
                 iou_threshold: float = 0.45):
        if not (0.0 <= iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be within [0, 1], got {iou_threshold}")
        self.engine = engine
        # Normalize mapper keys so board_id casing never silently misses the mapper.
        self.spatial_mappers = {str(k).strip().upper(): v for k, v in (spatial_mappers or {}).items()}
        self.spc_tracker = spc_tracker
        self.iou_threshold = iou_threshold

    def inspect_board(self, board_id: str, detections: list[DefectDetection],
                      board_serial: str | None = None, layer: str = "top") -> BoardDiagnosisReport:
        if detections is None:
            raise TypeError("detections must be a list (use [] for a clean board), got None")
        if layer not in ("top", "bottom"):
            raise ValueError(f"layer must be 'top' or 'bottom', got {layer!r}")
        board_id = str(board_id).strip().upper()
        # Every detection must belong to the board being inspected — mixing boards would
        # enrich with this board's mapper but retrieve with another board's KB filters.
        for d in detections:
            if not isinstance(d, DefectDetection):
                raise TypeError(f"detections must be DefectDetection objects, got {type(d).__name__}: {d!r}")
            if str(d.board_id).strip().upper() != board_id:
                raise ValueError(
                    f"detection board_id {d.board_id!r} != inspect_board board_id {board_id!r}")
        t0 = time.perf_counter()
        inspection_id = f"INSP-{uuid.uuid4().hex[:10].upper()}"
        nms_items = nms_detections(detections, iou_threshold=self.iou_threshold)
        mapper = self.spatial_mappers.get(board_id)
        rag_cache: dict[tuple, object] = {}
        findings: list[DefectFinding] = []
        rag_calls = 0
        for det, count in nms_items:
            if mapper is not None:
                det, src, xy_mm, dist_mm = mapper.enrich(det, layer=layer)
            else:
                src = "ocr" if det.nearest_silkscreen else "none"
                xy_mm, dist_mm = None, None
            # Key on the exact detection identity: bbox + actual confidence are part of the
            # report text (component_summary prints confidence), so detections at different
            # locations/confidences must never share a cached report.
            cache_key = (det.board_id, det.defect_type, det.cv_class,
                         det.nearest_silkscreen, det.severity, det.confidence,
                         tuple(det.bbox))
            if cache_key in rag_cache:
                rep = rag_cache[cache_key].model_copy(deep=True)
            else:
                rep = self.engine.diagnose(det)
                # Cache a DETACHED copy: the finding's report may still be mutated below
                # (conflict note) and must not pollute the cached entry.
                rag_cache[cache_key] = rep.model_copy(deep=True)
                rag_calls += 1
            if src == "ocr_cpl_conflict":
                note = f"Spatial cross-check warning: OCR and CPL disagreed near {xy_mm} mm."
                rep.line_alert = f"{rep.line_alert} {note}" if rep.line_alert else note
            findings.append(DefectFinding(
                detection=det, report=rep, designator_source=src,
                board_xy_mm=xy_mm, nearest_cpl_dist_mm=dist_mm, deduped_count=count))
        # Fallback for disposition=None must match BoardDiagnosisReport's validator
        # (verdict-derived), else construction raises; unknown dispositions fail
        # closed at "hold" priority (3) instead of crashing with a KeyError.
        board_disp = "pass" if not findings else max(
            (f.report.disposition or VERDICT_TO_DISPOSITION.get(f.report.verdict, "hold")
             for f in findings),
            key=lambda d: DISPOSITION_PRIORITY.get(d, 3))
        ordered_steps: list[str] = []
        for f in sorted(findings, key=lambda x: (
                REWORK_STAGE_ORDER.get(x.detection.defect_type, 99),
                x.detection.nearest_silkscreen or "ZZZ")):
            if f.report.disposition in {"rework", "hold"}:
                tag = f"[{f.detection.defect_type} @ {f.detection.nearest_silkscreen or 'UNKNOWN'}]"
                ordered_steps.extend(f"{tag} {step}" for step in f.report.rework_steps)
        spc_alerts = []
        if self.spc_tracker is not None:
            try:
                spc_alerts = self.spc_tracker.record_and_check(
                    inspection_id=inspection_id, board_id=board_id,
                    board_serial=board_serial, findings=findings)
            except Exception as e:
                # Logging must never lose the diagnosis itself.
                logger.warning("SPC record_and_check failed (%s: %s); returning report without SPC alerts",
                               type(e).__name__, e)
        return BoardDiagnosisReport(
            inspection_id=inspection_id, board_id=board_id, board_serial=board_serial,
            board_disposition=board_disp, findings=findings,
            ordered_rework_plan=ordered_steps, spc_alerts=spc_alerts,
            stats={"raw_detections": len(detections), "after_nms": len(nms_items),
                   "rag_calls": rag_calls,
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})
