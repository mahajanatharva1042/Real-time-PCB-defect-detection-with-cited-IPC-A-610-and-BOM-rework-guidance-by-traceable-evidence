"""Core RAG component — vision/phone layer plugs in via DefectDetection -> DiagnosisReport.
Factory layer: BoardInspector (triage) over SpatialBOMMapper + SPCTracker +
CorrectionsLedger; single-defect engine.diagnose() contract unchanged."""
try:
    from schemas import (BoardDiagnosisReport, BoardGeometry, ComponentPlacement,
                         CorrectionRecord, DefectDetection, DefectFinding,
                         DiagnosisReport, SPCAlert, Citation)
    from corrections import CorrectionsLedger, lint_correction
    from engine import PCBRagEngine, apply_policy_gate, verify_citations
    from indexer import PCBKnowledgeIndexer
    from ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text, ingest_cpl_csv
    from retriever import PCBContextRetriever
    from spc import SPCTracker
    from spatial_bom import SpatialBOMMapper
    from triage import BoardInspector, bbox_iou, nms_detections
    from vision_adapter import (Region, align_to_template, changed_regions,
                                detections_from_regions, grid_regions)
except ImportError:  # package-style import
    from .schemas import (BoardDiagnosisReport, BoardGeometry, ComponentPlacement,
                          CorrectionRecord, DefectDetection, DefectFinding,
                          DiagnosisReport, SPCAlert, Citation)
    from .corrections import CorrectionsLedger, lint_correction
    from .engine import PCBRagEngine, apply_policy_gate, verify_citations
    from .indexer import PCBKnowledgeIndexer
    from .ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text, ingest_cpl_csv
    from .retriever import PCBContextRetriever
    from .spc import SPCTracker
    from .spatial_bom import SpatialBOMMapper
    from .triage import BoardInspector, bbox_iou, nms_detections
    from .vision_adapter import (Region, align_to_template, changed_regions,
                                 detections_from_regions, grid_regions)

__all__ = ["DefectDetection", "DiagnosisReport", "Citation",
           "BoardDiagnosisReport", "BoardGeometry", "ComponentPlacement",
           "CorrectionRecord", "DefectFinding", "SPCAlert",
           "PCBKnowledgeIndexer", "PCBContextRetriever", "PCBRagEngine", "apply_policy_gate", "verify_citations",
           "Region", "changed_regions", "grid_regions", "detections_from_regions",
           "align_to_template", "CropLabel", "YoloCropClassifier",
           "detections_from_image", "detections_from_crops", "inspect_image", "parse_crop_spec",
           "docs_from_bom_csv", "docs_from_text",
           "docs_from_pdf", "docs_from_file", "ingest_cpl_csv",
           "SpatialBOMMapper", "BoardInspector", "bbox_iou", "nms_detections",
           "SPCTracker", "CorrectionsLedger", "lint_correction"]

# Lazy image_input exports (PEP 562): eager import here makes
# `python -m pcb_rag_core.image_input` emit a RuntimeWarning (module already in
# sys.modules when run as __main__). Attribute access still works identically.
_LAZY_IMAGE_INPUT = {"CropLabel", "YoloCropClassifier", "detections_from_image",
                     "detections_from_crops", "inspect_image", "parse_crop_spec"}


def __getattr__(name):
    if name in _LAZY_IMAGE_INPUT:
        from . import image_input as _ii
        return getattr(_ii, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_IMAGE_INPUT)
