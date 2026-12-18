# 11 — Factory-Intelligence Core (board-level engine)

Branch `feat/factory-intelligence-core`. Composes four stdlib-only subsystems (sqlite3/csv/math/json —
core deps stay pydantic-only, everything testable offline) around the unchanged single-defect
contract `PCBRagEngine.diagnose()`.

```
detections ─► IoU NMS ─► SpatialBOMMapper.enrich ─► RAG cache + diagnose() ─► policy gate
          ─► SPCTracker.record_and_check ─► worst-case rollup (scrap>hold>rework>pass) ─► BoardDiagnosisReport
Inspector corrections ─► lint_correction() ─► CorrectionsLedger (SQLite+JSONL) ─► KB (doc_type="correction")
eval/run_eval.py ─► Recall@2 / Spatial recovery / Faithfulness / FER / gate-block / latency
```

## Modules
| Module | Role |
|---|---|
| `spatial_bom.py` + `ingest.ingest_cpl_csv` | KiCad/Altium/JLCPCB pick-and-place → `ComponentPlacement`; aligned-image bbox px→board mm (ROI + origin aware); nearest component within `max_radius_mm` (default 6mm — beyond that a defect stays unattributed); OCR vs CPL reconciliation (`ocr`/`spatial_cpl`/`ocr_and_cpl`/`ocr_cpl_conflict`; conflict trusts CPL only ≤2.5mm, else keeps OCR and flags) |
| `triage.py` `BoardInspector` | class-aware IoU NMS (merged counts kept), spatial enrichment, within-board RAG cache keyed by `(board, family, cv_class, designator, severity, confidence, bbox)` — exact detection identity, so different locations/confidences never share a report, deterministic rollup, rework plan ordered bridge→scratch→missing (clear shorts first) |
| `spc.py` `SPCTracker` | SQLite `inspections`+`defect_events`; sliding window (last N boards OR T minutes): same designator+defect on ≥threshold distinct boards ⇒ `SPCAlert`; `export_heatmap()` bins coords (2mm) for golden-board overlay |
| `corrections.py` `CorrectionsLedger` | write-time IPC linter: non-waivable families (`solder_bridge`, `missing_component`) can't be downgraded to ACCEPTABLE; waiver language rejected; brief notes rejected; approved rules upserted to KB as `doc_type="correction"` (subordinate in engine hierarchy, 06 §5) |

Engine hardening in this branch: `_verify_citations()` drops hallucinated/wrong-type LLM
citations and resets excerpts to verbatim source text; raw `cv_class` `mousebite`/`pinhole`
now yield REWORK_REQUIRED (never the superficial-scratch pass), `open` REJECT (existing).

## Wiring
```python
from pcb_rag_core import (BoardGeometry, BoardInspector, ComponentPlacement, CorrectionsLedger,
    DefectDetection, PCBContextRetriever, PCBKnowledgeIndexer, PCBRagEngine, SPCTracker,
    SpatialBOMMapper, ingest_cpl_csv)
from pcb_rag_core.sample_kb import SAMPLE_DOCS

indexer = PCBKnowledgeIndexer(use_chroma=False); indexer.ingest_documents(SAMPLE_DOCS)
engine = PCBRagEngine(PCBContextRetriever(indexer.collection))          # mock if no GEMINI_API_KEY
geom = BoardGeometry(board_id="SENSOR-NODE-V2", image_width_px=640, image_height_px=640,
                     board_width_mm=50.0, board_height_mm=50.0)
placements = [ComponentPlacement(**p) for p in ingest_cpl_csv("data/cpl.csv", "SENSOR-NODE-V2")]
mapper = SpatialBOMMapper(geom, placements)
spc = SPCTracker(db_path="factory.db", threshold=3)
ledger = CorrectionsLedger(indexer=indexer, db_path="factory.db", jsonl_path="data/corrections.jsonl")
inspector = BoardInspector(engine, spatial_mappers={"SENSOR-NODE-V2": mapper}, spc_tracker=spc)
report = inspector.inspect_board("SENSOR-NODE-V2", board_serial="SNV2-0042", detections=[
    DefectDetection(board_id="SENSOR-NODE-V2", defect_type="missing_component", confidence=0.88,
                    bbox=[120, 140, 160, 175], nearest_silkscreen=None)])  # OCR-less → R12 via CPL
```

## Eval
`python eval/run_eval.py` — 28 deterministic board-level cases (8 core RAG, 6 spatial CPL, 4 triage,
5 policy-gate traps incl. gate-level hallucinated-citation blocking via `apply_policy_gate(bundle=…)`,
3 adversarial corrections, 2 SPC sequences), offline mock (fresh stack per case; `--live-llm` supported).
Metrics: facet Recall@2, spatial recovery, citation faithfulness, gate block rate,
False Escape Rate (defective boards passed), adversarial/SPC accuracy, p50/p95 latency → `eval/results.json`
+ `eval/SCORECARD.md` (pasted in README). Current: 28/28 PASS, FER 0.0% (0/21); pytest suite green (91 passed, 1 skipped in the dev env with cv2/google-genai present; more skips without optional deps).
Mock severity rule (demo heuristic): hairline ACCEPTABLE only when explicitly `cosmetic`+superficial;
`major`/`critical`→REJECT; `open`→REJECT, `mousebite`/`pinhole`→REWORK (SolderSight disposition mapping).
Note: these numbers validate the *core logic* on curated cases — they are not detector mAP/FER on photos (Stage 02).
