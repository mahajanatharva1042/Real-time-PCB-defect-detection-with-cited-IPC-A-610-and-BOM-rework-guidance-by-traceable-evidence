"""Template-diff demo (roadmap item 4): align a board photo to a golden reference,
diff on an 8x8 grid, and write an annotated overlay of the changed regions.

Usage:
  python eval/template_diff_demo.py --golden golden.jpg --test board.jpg --out diff_overlay.jpg
  python eval/template_diff_demo.py --golden bare.jpg --test assembled.jpg --out diff_overlay.jpg

Alignment is ORB+RANSAC homography (vision_adapter.align_to_template, fail-soft);
regions come from changed_regions (worst-first, max 5). For defect hunting the
golden photo should be a *working* board from a similar angle; diffing populated
vs bare boards instead highlights every placed component (presence diff).
"""
import argparse, io, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pcb_rag_core.vision_adapter import align_to_template, changed_regions  # noqa: E402


def align_and_diff(golden: bytes, test: bytes, max_regions: int = 5) -> tuple[bytes, list]:
    """Warp test onto golden, return (aligned_test_bytes, changed Regions worst-first)."""
    aligned = align_to_template(test, golden)
    return aligned, changed_regions(golden, aligned, max_regions=max_regions)


def annotate(image_bytes: bytes, regions, out_path) -> Path:
    from PIL import Image, ImageDraw
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    for r in regions:
        draw.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(255, 0, 0), width=3)
        draw.text((r.x1 + 2, r.y1 + 2), f"delta={r.delta:.0f}", fill=(255, 0, 0))
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=92)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden", required=True, help="reference (known-good) photo")
    ap.add_argument("--test", required=True, help="board photo under test")
    ap.add_argument("--out", default="diff_overlay.jpg", help="annotated overlay output")
    ap.add_argument("--max-regions", type=int, default=5, help="changed cells to report (worst-first)")
    args = ap.parse_args(argv)
    golden = Path(args.golden).read_bytes(); test = Path(args.test).read_bytes()
    aligned, regions = align_and_diff(golden, test, max_regions=args.max_regions)
    out = annotate(aligned, regions, args.out)
    print(json.dumps({
        "golden": args.golden, "test": args.test, "overlay": str(out),
        "aligned_changed": aligned != test,
        "regions": [{"bbox": r.bbox, "delta": r.delta} for r in regions],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
