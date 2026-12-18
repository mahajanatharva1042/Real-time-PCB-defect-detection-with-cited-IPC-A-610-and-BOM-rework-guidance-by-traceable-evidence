"""Image-based input (Stage 02): photo -> crops -> classifier -> detections -> board report.
Run: pytest tests/test_image_input.py -q"""
import importlib.util, io, json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from engine import PCBRagEngine
from image_input import (CropLabel, YoloCropClassifier, detections_from_crops,
                         detections_from_image, inspect_image, parse_crop_spec)
from indexer import PCBKnowledgeIndexer
from retriever import PCBContextRetriever
from sample_kb import SAMPLE_DOCS
from triage import BoardInspector
from vision_adapter import Region


def _png(draw_rect=False, size=640):
    Image = pytest.importorskip("PIL.Image")
    img = Image.new("RGB", (size, size), (31, 120, 60))
    if draw_rect:
        for y in range(100, 140):
            for x in range(100, 140):
                img.putpixel((x, y), (240, 240, 20))
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


def _inspector():
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    return BoardInspector(PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False))


def test_template_diff_photo_to_detection():
    seen = []
    def fake_classifier(crop, region):
        seen.append(crop)
        return CropLabel(defect_type="solder_bridge", confidence=0.92)
    dets = detections_from_image(_png(draw_rect=True), "SENSOR-NODE-V2",
                                 template=_png(), classifier=fake_classifier)
    assert len(dets) == 1 and dets[0].defect_type == "solder_bridge"
    assert dets[0].bbox[0] <= 100 < dets[0].bbox[2]  # region cell covering the drawn rect
    assert seen and seen[0][:3] == b"\xff\xd8\xff"  # classifier received a JPEG crop


def test_no_template_quadrants_and_skip_labels():
    def classifier(crop, region):
        return CropLabel(defect_type="hairline_scratch", severity="cosmetic", confidence=0.9) \
            if region.x1 == 0 else CropLabel()  # right half: not a defect
    dets = detections_from_image(_png(), "B1", classifier=classifier)
    assert len(dets) == 2 and all(d.bbox[0] == 0 for d in dets)


def test_classifier_required_and_assumed_path():
    with pytest.raises(ValueError):
        detections_from_image(_png(), "B1")
    dets = detections_from_image(_png(), "B1", template=_png(draw_rect=True),
                                 assumed_defect_type="hairline_scratch", assumed_confidence=0.8,
                                 assumed_severity="cosmetic")
    assert dets and dets[0].defect_type == "hairline_scratch" and dets[0].severity == "cosmetic"


def test_ocr_nearest_designator_attached():
    ocr = lambda img: [("hello", [0, 0, 10, 10]), ("R99", [600, 600, 620, 620]),
                       ("U4", [100, 100, 130, 130])]
    dets = detections_from_image(
        _png(draw_rect=True), "SENSOR-NODE-V2", template=_png(),
        classifier=lambda c, r: CropLabel(defect_type="solder_bridge", confidence=0.9), ocr=ocr)
    assert dets[0].nearest_silkscreen == "U4"  # nearest designator-pattern token, "hello" ignored


def test_cv_class_mapped_to_family_and_unknown_skipped():
    clf = lambda c, r: CropLabel(defect_type="hairline_scratch", cv_class="short", confidence=0.9)
    dets = detections_from_image(_png(), "B1", classifier=clf)
    assert dets and all(d.defect_type == "solder_bridge" and d.cv_class == "short" for d in dets)
    skip = lambda c, r: CropLabel(defect_type="banana", confidence=0.9)
    assert detections_from_image(_png(), "B1", classifier=skip) == []


def test_inspect_image_end_to_end_board_report():
    rep = inspect_image(_png(draw_rect=True), "SENSOR-NODE-V2", _inspector(),
                        template=_png(),
                        classifier=lambda c, r: CropLabel(defect_type="missing_component", confidence=0.9))
    assert rep.board_disposition == "rework" and rep.findings
    assert rep.findings[0].report.citations  # IPC rule cited even with no OCR/CPL label


class _FakeBoxes:
    def __init__(self, cls, conf): self.cls, self.conf = cls, conf
    def __len__(self): return len(self.cls)


class _FakeYOLO:
    names = {0: "short", 1: "open_circuit"}
    def __init__(self, boxes): self._boxes = boxes
    def predict(self, img, conf=0.25, verbose=False):
        class R: pass
        r = R(); r.boxes = self._boxes
        return [r]


def test_yolo_crop_classifier_mapping_and_empty():
    clf = YoloCropClassifier(model=_FakeYOLO(_FakeBoxes([0, 1], [0.4, 0.93])))
    label = clf(_png(), Region(0, 0, 10, 10))
    assert label.cv_class == "open_circuit" and label.confidence == 0.93
    assert label.defect_type is None or label.defect_type == "hairline_scratch"  # unmapped-in-ours -> None here
    empty = YoloCropClassifier(model=_FakeYOLO(_FakeBoxes([], [])))
    assert empty(_png(), Region(0, 0, 10, 10)).defect_type is None
    short = YoloCropClassifier(model=_FakeYOLO(_FakeBoxes([0], [0.9])))
    assert short(_png(), Region(0, 0, 10, 10)).defect_type == "solder_bridge"
    if importlib.util.find_spec("ultralytics") is None:
        with pytest.raises(ImportError):
            YoloCropClassifier(weights="best.pt")


def test_cli_image_to_report(tmp_path):
    pytest.importorskip("PIL.Image")
    tpl, shot = tmp_path / "tpl.png", tmp_path / "shot.png"
    tpl.write_bytes(_png()); shot.write_bytes(_png(draw_rect=True))
    root = os.path.join(os.path.dirname(__file__), "..")
    out = subprocess.run([sys.executable, "-m", "pcb_rag_core.image_input", str(shot),
                          "--board-id", "SENSOR-NODE-V2", "--template", str(tpl),
                          "--assume-defect-type", "solder_bridge"],
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rep = json.loads(out.stdout)
    assert rep["board_disposition"] == "rework" and rep["findings"]


# --- Crop-to-area inspection ---
def test_parse_crop_spec_px_fraction_name_and_dict():
    name, region, des = parse_crop_spec("U2:450,190,600,400", (762, 559))
    assert (name, region.bbox, des) == ("U2", [450, 190, 600, 400], "U2")
    name, region, des = parse_crop_spec("U2:0.59,0.34,0.79,0.72", (762, 559))
    assert region.bbox == [450, 190, 602, 402] and des == "U2"
    name, region, des = parse_crop_spec({"name": "pins", "box": [1, 2, 50, 60], "designator": "u1"}, (762, 559))
    assert (name, region.bbox, des) == ("pins", [1, 2, 50, 60], "U1")
    with pytest.raises(ValueError):
        parse_crop_spec("U1:10,10,5,20", (100, 100))  # degenerate


def test_detections_from_crops_tight_box_and_designator():
    clf = lambda c, r: CropLabel(defect_type="solder_bridge", confidence=0.9, box=(240, 240, 480, 480))
    dets = detections_from_crops(_png(), "SENSOR-NODE-V2", ["U4:0,0,320,320"], classifier=clf)
    assert len(dets) == 1 and dets[0].nearest_silkscreen == "U4"
    assert dets[0].bbox == [166, 166, 332, 332]  # tight box, not the whole crop
    assert dets[0].frame_source == "crop:U4"


def test_inspect_image_crops_end_to_end(tmp_path):
    rep = inspect_image(_png(), "SENSOR-NODE-V2", _inspector(),
                        crops=["U2:450,190,600,400"],
                        classifier=lambda c, r: CropLabel(defect_type="missing_component", confidence=0.9))
    assert rep.board_disposition == "rework"
    assert rep.findings[0].detection.nearest_silkscreen == "U2"
    assert rep.findings[0].detection.frame_source == "crop:U2"


def test_cli_bom_csv_ingested_for_board(tmp_path):
    pytest.importorskip("PIL.Image")
    bom = tmp_path / "bom.csv"
    bom.write_text("Designator,Value,Description\nU4,NE555,Timer IC\n", encoding="utf-8")
    shot = tmp_path / "shot.png"; shot.write_bytes(_png())
    root = os.path.join(os.path.dirname(__file__), "..")
    out = subprocess.run([sys.executable, "-m", "pcb_rag_core.image_input", str(shot),
                          "--board-id", "SENSOR-NODE-V2", "--bom", str(bom),
                          "--crop", "U4:0,0,320,320", "--assume-defect-type", "solder_bridge"],
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rep = json.loads(out.stdout)
    f0 = rep["findings"][0]
    assert "NE555" in f0["report"]["component_summary"]  # from user BOM, not sample KB
    assert "BOM-SENSOR-NODE-V2-U4" in [c["source_id"] for c in f0["report"]["citations"]]


def test_cli_crop_mode(tmp_path):
    pytest.importorskip("PIL.Image")
    shot = tmp_path / "shot.png"; shot.write_bytes(_png())
    root = os.path.join(os.path.dirname(__file__), "..")
    out = subprocess.run([sys.executable, "-m", "pcb_rag_core.image_input", str(shot),
                          "--board-id", "SENSOR-NODE-V2",
                          "--crop", "U4:0,0,320,320", "--assume-defect-type", "solder_bridge"],
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rep = json.loads(out.stdout)
    assert rep["board_disposition"] == "rework"
    assert rep["findings"][0]["detection"]["nearest_silkscreen"] == "U4"
