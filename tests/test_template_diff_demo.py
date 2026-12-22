"""Template-diff demo (roadmap item 4): alignment + diff + overlay on synthetic pair."""
import io, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
import pytest
from template_diff_demo import align_and_diff, annotate


def _png(rect=False):
    Image = pytest.importorskip("PIL.Image")
    img = Image.new("RGB", (640, 640), (255, 255, 255))
    if rect:
        for y in range(100, 140):
            for x in range(100, 140):
                img.putpixel((x, y), (0, 0, 0))
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


def test_align_and_diff_finds_changed_cell(tmp_path):
    aligned, regions = align_and_diff(_png(), _png(rect=True))
    assert regions and any(r.x1 <= 100 < r.x2 and r.y1 <= 100 < r.y2 for r in regions)
    out = annotate(aligned, regions, tmp_path / "overlay.jpg")
    assert out.exists() and out.stat().st_size > 0
