"""Audit loop-1 regression tests: defects confirmed by execution probes.
Run: pytest tests/test_audit_loop1.py -q"""
import io, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
import pytest
from corrections import CorrectionsLedger
from engine import PCBRagEngine, verify_citations
from image_input import CropLabel, YoloCropClassifier, detections_from_image, nearest_designator
from indexer import PCBKnowledgeIndexer
from ingest import docs_from_bom_csv
from retriever import PCBContextRetriever
from sample_kb import SAMPLE_DOCS
from schemas import Citation, DefectDetection, DiagnosisReport
from triage import BoardInspector
from vision_adapter import Region, changed_regions, grid_regions


def _png(w=640, h=640, rect=False):
    Image = pytest.importorskip("PIL.Image")
    img = Image.new("RGB", (w, h), (31, 120, 60))
    if rect:
        for y in range(100, 140):
            for x in range(100, 140):
                img.putpixel((x, y), (240, 240, 20))
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


def test_grid_regions_tiny_image_and_remainder_coverage():
    regions = grid_regions(_png(1, 1), grid=2)  # used to crash on zero-width Region
    assert regions and all(r.x2 > r.x1 and r.y2 > r.y1 for r in regions)
    cols = grid_regions(_png(65, 65), grid=2)
    assert max(r.x2 for r in cols) == 65 and max(r.y2 for r in cols) == 65  # no dropped strip


def test_changed_regions_rejects_negative_max_regions():
    with pytest.raises(ValueError):
        changed_regions(_png(), _png(rect=True), max_regions=-1)


def test_nearest_designator_skips_malformed_tokens():
    assert nearest_designator([("U4", [1, 2]), ("R12", "junk"), ("C22", [0, 0, 10, 10])],
                              Region(0, 0, 20, 20)) == "C22"


def test_classifier_failure_isolated_per_region():
    def flaky(crop, region):
        if region.x1 == 0:
            raise RuntimeError("boom")
        return CropLabel(defect_type="solder_bridge", confidence=0.9)
    dets = detections_from_image(_png(), "B1", classifier=flaky)
    assert len(dets) == 2  # left half skipped+logged, right half still reported


def test_invalid_assumed_type_fails_fast_not_silent_pass():
    with pytest.raises(ValueError):
        detections_from_image(_png(), "B1", assumed_defect_type="banana")


def test_read_bytes_rejects_int_input():
    with pytest.raises(TypeError):
        detections_from_image(12345, "B1", assumed_defect_type="solder_bridge")


def test_yolo_classifier_handles_list_names():
    class Boxes:
        cls, conf = [0], [0.9]
        def __len__(self): return 1
    class FakeYOLO:
        names = ["short"]
        def predict(self, img, conf=0.25, verbose=False):
            class R: boxes = Boxes()
            return [R()]
    label = YoloCropClassifier(model=FakeYOLO())(_png(), Region(0, 0, 10, 10))
    assert label.cv_class == "short" and label.defect_type == "solder_bridge"


def test_verify_citations_skips_empty_text_hits():
    rep = DiagnosisReport(component_summary="x", verdict="REWORK_REQUIRED", ipc_reference="i",
                          root_cause_hypothesis="r", rework_steps=["s"],
                          citations=[Citation(source_id="D1", doc_type="bom", excerpt="x")])
    out = verify_citations(rep, {"bom": [{"id": "D1", "text": "", "metadata": {"doc_type": "bom"}}]})
    assert out.citations == []  # dropped instead of crashing on empty excerpt


def test_triage_none_disposition_falls_back_to_verdict_mapping():
    class StubEng:
        def diagnose(self, det):
            return DiagnosisReport(component_summary="x", verdict="ACCEPTABLE_WITH_MONITORING",
                                   disposition=None, ipc_reference="i", root_cause_hypothesis="r",
                                   rework_steps=["s"], citations=[])
    rep = BoardInspector(StubEng()).inspect_board(
        "SENSOR-NODE-V2", [DefectDetection(board_id="SENSOR-NODE-V2", defect_type="hairline_scratch",
                                           confidence=0.9, bbox=[1, 1, 9, 9], severity="cosmetic")])
    assert rep.board_disposition == "pass"  # validator-compatible fallback, no crash


def test_inspect_board_rejects_dict_detections_clearly():
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    eng = PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False)
    with pytest.raises(TypeError, match="DefectDetection"):
        BoardInspector(eng).inspect_board("SENSOR-NODE-V2", [{"defect_type": "solder_bridge"}])


def test_bom_duplicate_designator_warned_and_deduped(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_text("Designator,Value\nU4,OLD\nU4,NEW\nR1,10k\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="duplicate designator"):
        docs = docs_from_bom_csv(p, "B1")
    assert [d["id"] for d in docs] == ["BOM-B1-U4", "BOM-B1-R1"]
    assert "OLD" in docs[0]["text"]  # first row wins, deterministic


def test_corrupt_image_bytes_raise_clear_valueerror():
    with pytest.raises(ValueError, match="could not read image"):
        detections_from_image(b"not an image", "B1",
                              classifier=lambda c, r: CropLabel(defect_type="solder_bridge", confidence=0.9))


def test_cli_missing_file_is_clean_error_not_traceback():
    import subprocess
    root = os.path.join(os.path.dirname(__file__), "..")
    out = subprocess.run([sys.executable, "-m", "pcb_rag_core.image_input", "C:\\nonexistent\\nope.jpg",
                          "--board-id", "X", "--assume-defect-type", "solder_bridge"],
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 2 and "error:" in out.stderr and "Traceback" not in out.stderr


def test_correction_empty_inspector_rejected():
    idx = PCBKnowledgeIndexer(use_chroma=False)
    rec = CorrectionsLedger(indexer=idx).record_correction(
        report_id="R", board_id="B1", defect_type="hairline_scratch",
        verdict_override="ACCEPTABLE_WITH_MONITORING",
        note="Outer mask scuff verified at 20x microscope, copper intact.", inspector="  ")
    assert rec.approved is False and "Inspector identity" in (rec.rejection_reason or "")
