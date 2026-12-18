# 05 — CV/ML Specification (Vision Layer — future module, frozen contract)
Feeds FR-01..04. Model itself is **not** in this repo yet; this spec is the build/eval contract.

## 1. Task
Object detection on full-board frames: class ∈ {`solder_bridge`, `missing_component`, `hairline_scratch`} + bbox + confidence. Then OCR nearest silkscreen → `DefectDetection` (04).

## 2. Datasets (starter / public)
- **PKU-Market-PCB:** synthetic+real; missing hole, mouse bite, open circuit, short, spur, spurious copper — map pseudo-labels to our 3 classes, validate mapping manually.
- **DeepPCB:** 1,500 template/test image pairs — good for *missing component* via template diff baseline.
- **Own phone captures (required):** real lighting/glare/focus distribution of target shop; public sets alone will not transfer. Collect ≥300 boards/class ambition, annotate bbox tightly (bridge = pin-pair span, scratch = full gouge line, missing = pad footprint).

Split by **board serial/session, not random frame** (prevent leakage). Hold out test set untouched until final eval.

## 3. Models & training
Baseline: YOLO11 (or RT-DETR) fine-tune, input 1280+, mosaic off late epochs. Tiny-defect tactics: tiling/SAHI-style crops on 4K phone frames, copy-paste augmentation for bridges, glare simulation (bright specular blobs as negatives), class-weighted loss (scratches hardest). Export ONNX; server-side inference v1 (phone thin client).

### Ready-made model shortlist (researched 2026-12, see chat notes)
**Critical filter — domain match:** most HF "PCB defect" weights are *bare-board* (DeepPCB/PKU: copper defects, no components). Our Stage 02 is *assembled-board* (solder joints + placed components, phone photos). A bare-board model applied to a populated board is a domain mismatch regardless of its headline mAP. Also distrust headline 0.98 mAP50 on DeepPCB: board-grouped (leakage-free) evals drop to ~0.84 vs ~0.96 random-split (betty0/steven0226 study).

| Candidate | Type | Classes vs ours | Reported test mAP@0.5 | Verdict |
|---|---|---|---|---|
| `ParsaVictor/pcb-solder-defect-detection-yolo26` (YOLO26m, 21.8M, 800px) | **Assembled** solder AOI | `solder_bridge` ✓ exact, `missing_component` ✓ exact (+7 more); no scratch (`physical_damage` closest) | 0.895 (board-isolated test; bridge AP50 0.934/recall 88%, missing 0.967/93%), ~86ms T4, MIT weights | **Best ready-to-use** for 2 of our 3 classes — evaluate FER on own phone photos first |
| `P-E-R-O/unified-pcb-defects-16c` dataset (CC-BY-4.0) | Dataset to train on | 16 classes incl. both assembled + bare-board, deduped, board-isolated splits | YOLO26n benchmark in card: 0.898 overall, 4.01ms/T4, 5.5MB | **Best training set** for fine-tuning own YOLO11 (covers scratch via bare-board classes) |
| `DevendraG1/Annotra-YOLO11n-DeepPCB` (5.5MB) | Bare-board | DeepPCB 6 → our families via `CV_CLASS_TO_FAMILY` | 0.973 on official 500-img test | Good lightweight bare-board/scratch baseline |
| `Janani-V/pcb-defect-yolov8s-deeppcb` (YOLOv8s) | Bare-board | DeepPCB 6 | 0.985 *validation* (random split — leakage-inflated, treat with caution) | Baseline only; re-evaluate board-grouped |
| `devanshty/Inspection-Engine` (YOLO11s, PT+ONNX) | Assembled (claimed) | solder bridge, missing, lifted pads | **none reported** — no dataset/metrics on card | Try-and-evaluate candidate only, unverified |

Architecture consensus from 2025–26 comparisons: YOLO11 = best speed/accuracy balance for online lines; YOLOv10 = best offline accuracy after long training; RT-DETR = highest raw recall but ~32M params/103 GFLOPs, impractical at the edge. Plan: evaluate ParsaVictor solder model zero-shot on own captures → fine-tune YOLO11s on unified-16c + own phone data (adds `hairline_scratch`) → gate release on own FER, not published mAP.

## 4. Metrics (release gates)
- **mAP@0.5:** per class AP at IoU≥0.50, averaged over classes. Gate ≥0.80 overall; report per-class (scratch expected lowest).
- **False Escape Rate (FER)** = defective boards passed as OK / all defective boards. Gate <1%. Tune confidence threshold for **recall-first** operating point: target recall ≥0.99 on bridges/missing, accept more false alarms (human second look) over escapes.
- Also track: precision (false-alarm burden), latency/frame, per-lighting-condition breakdown (glare subset FER reported separately).
- Confusion audit: every test-set escape gets root-cause (too small? glare? label error?) before threshold changes.

## 5. Phone capture constraints (software must handle, ops must respect)
| Issue | Mitigation |
|---|---|
| Autofocus hunting on shiny boards | lock focus/exposure at fixed stand height; reject blurry frames (sharpness check → retake prompt) |
| Blur <8–10 cm, macro need | clip-on macro lens, or capture 4K + crop region of interest |
| Flash glare = fake bridges | flash OFF; diffuse lamp/ring light; glare-augmented training negatives |
| Motion on conveyor | short exposure, frame debounce in stream mode (04 §2) |
| Perspective tilt vs template (template-diff path only) | homography warp test frame → golden board (ORB + RANSAC) **before** grid diff — implemented as `vision_adapter.align_to_template()` (fails soft to unaligned frame); DeepPCB pairs are pre-aligned, phone frames are not |

## 6. OCR (silkscreen)
PaddleOCR over frame; associate nearest OCR token to bbox (distance-weighted, must match `^[URC][0-9]+$` pattern). Unreadable ⇒ `nearest_silkscreen=null` (retriever then correctly returns no BOM hit — see 06).

## 7. Adapter interface
`detect(frame, board_id?) -> list[DefectDetection]` — the *only* function the app/CV work needs to deliver. Until the YOLO model exists, `run_test.py` mocks it.

**Image input implemented (`pcb_rag_core/image_input.py`, branch `feat/image-input-stage02`):**
`detections_from_image(photo, board_id, template=?, classifier=?, ocr=?) -> list[DefectDetection]` —
template-diff crops against a golden photo (aligned via `align_to_template`) or quadrant grid without
one; per-crop classifier protocol `CropLabel(defect_type, cv_class, confidence, severity)`
(`defect_type=None` skips the region; `cv_class` mapped via `CV_CLASS_TO_FAMILY`);
`YoloCropClassifier(weights)` wraps Ultralytics weights lazily (e.g. researched ParsaVictor solder
model — ultralytics not a core dep); optional OCR callable attaches nearest designator token.
`inspect_image(...)` chains detections into `BoardInspector`; CLI: `python -m pcb_rag_core.image_input
board.jpg --board-id X [--template golden.jpg] [--weights best.pt|--assume-defect-type solder_bridge] [--cpl bom.csv]`.
**Crop-to-area mode:** `--crop "U2:x1,y1,x2,y2"` (repeatable; px or 0..1 fractions; zone name becomes the
designator when it matches silkscreen pattern) inspects only those areas at zoom level via
`detections_from_crops()` — for joint-level close-ups where whole-frame detection misses tiny defects.
Note: the researched solder weights are SMD-domain; on through-hole hobby boards even joint crops
yield no detections (verified) — crop mode needs a domain-matched classifier to be effective there.

**Template-diff proposals (adopted from SolderSight reference, docs/10):** when a known-good template photo of the same board exists, `pcb_rag_core/vision_adapter.py:changed_regions()` proposes crops (8×8 grid diff, worst-first, 480px upscaled) for the classifier — reference eval: whole-board judging 0.26–0.44 disposition accuracy vs 0.60–0.97 from crops. Without a template, `grid_regions()` quadrants are the fallback. DeepPCB ground truth (`x1 y1 x2 y2 code`) seeds detections via `detections_from_annotations()` — two-stage taxonomy (docs/10): raw label preserved in `cv_class` (open/short/mousebite/spur/spurious_copper/pinhole, for per-class mAP), canonical IPC family in `defect_type` via `CV_CLASS_TO_FAMILY`. All 6 codes map; unknown codes raise.
