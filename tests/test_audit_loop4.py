"""Audit loop-4: RuntimeWarning lazy imports, tight boxes, full-frame mode, mock honesty.
Run: pytest tests/test_audit_loop4.py -q"""
import importlib.util, io, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from engine import PCBRagEngine
from image_input import CropLabel, detections_from_image, make_ocr
from indexer import PCBKnowledgeIndexer
from retriever import PCBContextRetriever
from sample_kb import SAMPLE_DOCS
from schemas import DefectDetection


def _png(w=640, h=640):
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO(); Image.new("RGB", (w, h), (31, 120, 60)).save(buf, format="PNG")
    return buf.getvalue()


def test_package_import_is_lazy_no_runtime_warning():
    code = ("import sys, pcb_rag_core; "
            "assert 'pcb_rag_core.image_input' not in sys.modules, 'eager import!' ; "
            "f = pcb_rag_core.detections_from_image; "
            "assert 'pcb_rag_core.image_input' in sys.modules; print('lazy-ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert out.returncode == 0 and "lazy-ok" in out.stdout and "RuntimeWarning" not in out.stderr


def test_cli_has_no_runtime_warning(tmp_path):
    pytest.importorskip("PIL.Image")
    Image = pytest.importorskip("PIL.Image")
    tpl, shot = tmp_path / "t.png", tmp_path / "s.png"
    for p in (tpl, shot):
        buf = io.BytesIO(); Image.new("RGB", (64, 64)).save(buf, format="PNG"); p.write_bytes(buf.getvalue())
    root = os.path.join(os.path.dirname(__file__), "..")
    out = subprocess.run([sys.executable, "-m", "pcb_rag_core.image_input", str(shot),
                          "--board-id", "B1", "--template", str(tpl),
                          "--assume-defect-type", "solder_bridge"],
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "RuntimeWarning" not in out.stderr


def test_tight_box_mapped_from_crop_to_image():
    def clf(crop, region):
        return CropLabel(defect_type="solder_bridge", confidence=0.9, box=(240, 240, 480, 480))
    dets = detections_from_image(_png(), "B1", classifier=clf)
    top_left = [d for d in dets if d.bbox[0] < 320 and d.bbox[1] < 320][0]
    # crop box for quadrant [0,0,320,320] is (0,0,332,332) resized to 480 -> scale 332/480
    assert top_left.bbox == [166, 166, 332, 332]


class _FullFrameFake:
    def detect_full(self, img):
        return [CropLabel(defect_type="solder_bridge", cv_class="solder_bridge", confidence=0.9, box=(10, 10, 50, 60)),
                CropLabel(defect_type="missing_component", cv_class="missing_component", confidence=0.8, box=(100, 100, 140, 150))]


def test_full_frame_mode_returns_all_tight_boxes():
    dets = detections_from_image(_png(), "B1", classifier=_FullFrameFake(), full_frame=True)
    assert [d.bbox for d in dets] == [[10, 10, 50, 60], [100, 100, 140, 150]]
    assert [d.defect_type for d in dets] == ["solder_bridge", "missing_component"]
    with pytest.raises(ValueError, match="cannot combine"):
        detections_from_image(_png(), "B1", classifier=_FullFrameFake(), full_frame=True, template=_png())


def test_mock_prefixes_family_log_when_designator_unknown():
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    eng = PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False)
    r = eng.diagnose(DefectDetection(board_id="SENSOR-NODE-V2", defect_type="hairline_scratch",
                                     confidence=0.9, bbox=[300, 400, 520, 415], severity="cosmetic"))
    assert r.root_cause_hypothesis.startswith("Family-level history (designator unknown")


def test_make_ocr_clear_error_when_no_engine_installed():
    if importlib.util.find_spec("paddleocr") or importlib.util.find_spec("easyocr"):
        pytest.skip("an OCR engine is installed in this env")
    with pytest.raises(ImportError, match="paddleocr"):
        make_ocr()
