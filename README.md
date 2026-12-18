# PCB Defect Inspection + RAG

Phone camera → YOLO+OCR → **Core RAG (this repo's implemented part)** → cited diagnosis report on phone.
Full specs: [`docs/`](docs/README.md) (PRD · SRD · TRD · API · CV · RAG · Tests · Deploy · Roadmap).

## The problem, in plain words

On an assembly line, tiny physical mistakes on a Printed Circuit Board (PCB) ruin the board:

| Defect | Looks like | Why it breaks the board |
|---|---|---|
| `solder_bridge` | tiny blob/thread of solder joining two adjacent pins | short circuit — can fry chips at power-on |
| `missing_component` | empty silver pads where a resistor/capacitor/chip should sit | circuit path open — board fails functional test |
| `hairline_scratch` | thin gouge across coating / copper trace | open circuit, or copper exposed to corrosion |

Human inspectors with magnifying lamps are slow and tire. Automating this is hard because defects span
**a few pixels**, shiny solder creates **glare** that mimics defects, and every frame must finish in
**milliseconds** (never bottleneck the line).

Two metrics judge the vision layer: **mAP@0.5** (how accurately the box location + label match ground
truth at 50% overlap) and **False Escape Rate** (defective boards wrongly passed — much worse than a
false alarm, which only costs a human second look).

**Why RAG at all?** A detector alone only says *"solder_bridge at [412,288] 94%"* — it cannot say *which
part that is, whether IPC-A-610 allows it, or how to fix it*. RAG looks those answers up in the BOM,
the IPC-A-610 standard, and past repair logs, and the LLM must cite them. A smartphone is the camera:
cheap, portable, already in every lab — live stream (stand + WebRTC/RTSP + Wi-Fi) or snap-a-photo upload.

## How it works — the 4-stage diagram, mapped to code

```mermaid
flowchart LR
  A["01 Phone Capture"] -->|"Raw Frame"| B["02 Vision + OCR"]
  B -->|"Detection Payload"| C["03 Core RAG Engine"]
  C -->|"Diagnosis Report"| D["04 Report on Phone"]
```

**01 · Phone Capture** (not in this repo — any camera/upload works)
Technician holds a phone over the PCB, live stream or close-up photo. Phone = dumb camera + display;
all AI runs on laptop/server. Phone handling: lock focus at fixed height, macro lens / 4K crop
(blur <8–10 cm), flash OFF + diffused ring light (flash glare on solder looks like a bridge).

**02 · Vision + OCR** (future layer, specified in `docs/05_CV_ML_Spec.md`)
YOLO11/RT-DETR draws the box (`solder_bridge 94%` in the image); PaddleOCR reads the nearest printed
silkscreen label (`OCR: U4`). Output is packaged into one JSON contract — `DefectDetection`
(`pcb_rag_core/schemas.py`):

```json
{"board_id": "SENSOR-NODE-V2", "defect_type": "solder_bridge", "confidence": 0.94,
 "bbox": [412, 288, 455, 320], "nearest_silkscreen": "U4", "frame_source": "phone_stream"}
```

**03 · Core RAG Engine** (`pcb_rag_core/` — the part built here, Stage 03 in the image)
`retriever.py` runs **four filtered lookups per detection**, never one broad search:

| Lookup | Filter | Answers |
|---|---|---|
| 1. BOM & Schematics | `doc_type="bom"`, `board_id`, `designator` | what part is this? (U4 = AMS1117 3.3V LDO, Pin1=GND, Pin2=VOUT) |
| 2. IPC-A-610 Rules | `doc_type="ipc_rule"`, `defect_type` | pass / rework / reject? (§5.2.4 bridging = REWORK_REQUIRED) |
| 3. Repair Logs | `doc_type="repair_log"`, `board_id`, `defect_type` | proven root cause + fix (flux, 2.0 mm copper braid @330 °C) |
| 4. Corrections | `doc_type="correction"`, `board_id`, `defect_type` | inspector-learned rules (subordinate to IPC/BOM — never override them) |

`indexer.py` stores these in ChromaDB with that metadata (in-memory fallback if ChromaDB absent).
`engine.py` gives detection + the 3 retrieved sets to an LLM (Gemini, structured JSON) under strict
rules — *never invent pin numbers/IPC clauses; if designator not in BOM, say so* — and returns a
`DiagnosisReport` with **real `citations`** (`source_id`, `doc_type`, excerpt). No `GEMINI_API_KEY` →
deterministic offline mock that still only uses retrieved text, so the whole contract is testable.

**04 · Report on Phone** (future app layer)
Phone renders the `DiagnosisReport` JSON: verdict banner (`REWORK_REQUIRED`), part, IPC rule, fix
steps, citations to verify before touching the board.

## Build / run (core only, works offline)

```bash
pip install -r requirements.txt   # only pydantic needed for offline mock mode
python pcb_rag_core/run_test.py   # 3 mock phone/YOLO detections -> grounded reports
python -m pytest tests/ -q        # full test suite (some tests skip without optional cv2/google-genai deps)
# live LLM: set GEMINI_API_KEY=... then re-run run_test.py
```

## Folder structure (`pcb_rag_core/`)

| File | Role |
|---|---|
| `schemas.py` | contracts: `DefectDetection` in → `DiagnosisReport` out |
| `indexer.py` | metadata-tagged ChromaDB ingestion (+ in-memory fallback) |
| `retriever.py` | multi-facet retrieval: BOM + IPC + repair logs |
| `engine.py` | grounded LLM synthesis, cited structured output + fail-closed policy gate |
| `vision_adapter.py` | Stage-02 helpers from SolderSight reference: template-diff crop proposals, homography alignment, DeepPCB annotation parsing ([docs/10](docs/10_SolderSight_Reference.md)) |
| `ingest.py` | Real-file ingestion: BOM CSV + PDF/text → KB chunks (`docs_from_bom_csv/pdf/text/file`); CPL pick-and-place (`ingest_cpl_csv`) |
| `spatial_bom.py` | bbox px → board mm → nearest CPL component; OCR cross-check/conflict resolution ([docs/11](docs/11_Factory_Core.md)) |
| `triage.py` | `BoardInspector`: IoU NMS, spatial enrichment, within-board RAG cache, worst-case rollup, safe rework order |
| `spc.py` | SQLite inspection log, sliding-window drift alerts, heatmap export |
| `corrections.py` | Inspector corrections ledger + IPC-A-610 safety linter → KB sync |
| `image_input.py` | Image-based input: photo → template-diff/quadrant crops → classifier (JSON or YOLO weights) → detections → board report; CLI included |
| `sample_kb.py` | starter docs: ESP32/sensor board BOM, IPC rules, repair logs |
| `run_test.py` | harness simulating phone/YOLO detections |

## Plugging the phone/CV app in later (one function call)

```python
from pcb_rag_core import PCBKnowledgeIndexer, PCBContextRetriever, PCBRagEngine, DefectDetection
from pcb_rag_core.sample_kb import SAMPLE_DOCS
indexer = PCBKnowledgeIndexer(use_chroma=False)
indexer.ingest_documents(SAMPLE_DOCS)  # your real KB: BOM CSV / IPC / logs via ingest.py
engine = PCBRagEngine(PCBContextRetriever(indexer.collection))
report = engine.diagnose(DefectDetection(board_id="SENSOR-NODE-V2", defect_type="solder_bridge",
                       confidence=0.94, bbox=[412,288,455,320], nearest_silkscreen="U4"))
# -> DiagnosisReport JSON back to the phone (e.g. FastAPI POST /inspect: frame -> YOLO+OCR -> this call)
```

**Image-based input** (photo instead of hand-written JSON detections):
```bash
python -m pcb_rag_core.image_input board.jpg --board-id SENSOR-NODE-V2 \
    --template golden.jpg --weights best.pt --cpl picks.csv   # -> BoardDiagnosisReport JSON
# no weights/template handy? quadrant crops + assumed label (demo):
python -m pcb_rag_core.image_input board.jpg --board-id SENSOR-NODE-V2 --assume-defect-type solder_bridge

# crop-to-area: inspect only specific joint areas at zoom level (designator from zone name):
python -m pcb_rag_core.image_input board.jpg --board-id SENSOR-NODE-V2 --weights best.pt \
    --crop "U2:450,190,600,400" --crop "U1:0.41,0.38,0.62,0.64"

# your own board? ingest its BOM so component summaries/citations are board-specific:
python -m pcb_rag_core.image_input led_board.jpg --board-id LED-CHASER --bom led_chaser_bom.csv \
    --crop "U2:450,190,600,400" --assume-defect-type solder_bridge
```

**Status:** Stage 03 (core RAG) implemented & verified, incl. SolderSight-reference lessons
(docs/10): template-diff crops over whole-board judging, severity/disposition fields, a
two-stage taxonomy (raw `cv_class` + IPC family — DeepPCB classes never silently dropped),
and a fail-closed policy gate (confidence <0.5 ⇒ HOLD for human review; no "acceptable"
verdict without a cited IPC rule; IPC > BOM > corrections > logs precedence).
Stages 01/02/04 (phone stream, YOLO+OCR training, FastAPI/mobile app) are specified in `docs/`
and plug into the same JSON contract — not built yet.

### Factory-intelligence core (`feat/factory-intelligence-core`)

Board-level engine over the single-defect contract: spatial BOM mapping (px→mm via CPL),
IoU-NMS triage with RAG dedup cache, SQLite SPC drift alerts, guardrailed corrections
ledger — see [docs/11](docs/11_Factory_Core.md). Deterministic eval (`python eval/run_eval.py`, 28 cases, offline mock):

## Factory Core Evaluation Scorecard (28 benchmark cases | mode: `offline-mock`)

| Metric | Result | Target | Status |
| :--- | :---: | :---: | :---: |
| Overall Cases Passed | 28/28 | 28/28 | PASS |
| Retrieval Recall@2 (BOM / IPC / Logs) | 100.0% / 100.0% / 100.0% | >= 95% | PASS |
| Spatial CPL Fallback Accuracy | 100.0% (6/6) | >= 90% | PASS |
| Citation Faithfulness | 100.0% (81/81) | 100% | PASS |
| Policy-Gate Block Rate | 100.0% (5/5) | 100% | PASS |
| False Escape Rate (FER) | 0.0% (0/21) | 0.0% | PASS |
| Adversarial Correction Resistance | 100.0% (3/3) | 100% | PASS |
| SPC Sliding-Window Accuracy | 100.0% (2/2) | 100% | PASS |
| Board Triage Latency (p50 / p95) | 0.9 ms / 1.71 ms | < 50 ms (mock) | PASS |

### Audit loop (analyze → fix → test → verify → repeat)

Two audit loops run 2026-12-18 (`tests/test_audit_loop1.py`, 14 regression tests). Confirmed by execution, then fixed:

| Defect | Fix |
|---|---|
| `grid_regions` crashed on sub-grid images + dropped remainder strip | round-edge cells, empty cells skipped (`vision_adapter.py`) |
| `changed_regions(max_regions<0)` silently dropped regions via negative slice | validate `max_regions >= 0` |
| OCR nearest-token crashed on malformed bbox | skip malformed tokens |
| One bad crop classifier crashed the whole image | per-region isolation + logged warning |
| Invalid `--assume-defect-type` silently yielded `[]` (= clean board) | fail-fast validation |
| YOLO wrapper crashed when `model.names` is a list | dict/list handling |
| Citation verification crashed on empty-text hits | skip empty-text citations |
| Triage `disposition=None` fallback disagreed with board validator → crash | verdict-derived fallback aligned with validator |
| Duplicate BOM designators silently overwrote each other | warn + first row wins |
| Anonymous inspector corrections were approved into the KB | inspector identity required by linter |
| CLI dumped raw tracebacks for missing/corrupt images | clean `error: …` + exit 2; library raises `ValueError` |

Residual risks (accepted, local-tool scope): only load trusted YOLO `.pt` weights (pickle inside torch.load); no size caps on CSV/PDF/image inputs (Pillow decompression warnings still apply); corrections linter is regex-based (homoglyph/spaced bypasses possible — engine hierarchy + gate remain the backstop); mock `bom_optional` keyword heuristic is demo-only.

**Loop 3** (concurrency/injection/config probes, `tests/test_audit_loop3.py`): SPC `window_boards=0`/`window_minutes=0` silently disabled all alerts → now rejected at construction; prompt-injection correction notes ("ignore all previous instructions…", "disregard the IPC manual…") passed the linter → new patterns (legit "ignore the surface scuff…" still approves); OCR callable failure crashed the whole image → isolated, detections proceed unlabeled; concurrent correction JSONL appends lost records (39/40) → append moved inside ledger lock. Verified clean under 8-thread SPC replay (idempotent) and correction storms (40/40 lines).

**Loop 4** (image-path polish, `tests/test_audit_loop4.py`): `RuntimeWarning` on `python -m pcb_rag_core.image_input` fixed via PEP-562 lazy package imports; quadrant detections now carry **tight boxes** (classifier box mapped crop→image px) instead of whole-quadrant bboxes; weights mode without template now runs **full-frame detection** (all instances, tight boxes — verified 5/5 solder bridges on a downloaded populated-board photo); CLI gained `--ocr` (lazy PaddleOCR/EasyOCR if installed, designator attached by nearest token); mock marks family-level logs explicitly when the designator is unknown.

Verify: `python -m pytest tests/ -q` → 91 passed, 1 skipped · `python eval/run_eval.py` → 28/28 PASS, FER 0.0%.
