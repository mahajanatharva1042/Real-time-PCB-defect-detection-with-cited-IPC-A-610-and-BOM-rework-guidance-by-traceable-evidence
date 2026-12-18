"""Corrections ledger: inspector feedback, linted at write time, synced to KB.

Enforces the engine authority hierarchy (IPC-A-610 > BOM > Corrections > Logs)
at the point of entry: safety-critical families can never be downgraded to
"acceptable" by a learned rule, and waiver language ("ship as-is") is rejected
deterministically. Only approved corrections enter the knowledge base, as
doc_type="correction" chunks the retriever already fetches. Stdlib only.
"""
import logging, re, sqlite3, threading, uuid
from pathlib import Path

logger = logging.getLogger(__name__)
JSONL_MAX_BYTES = 10_000_000  # rotate corrections audit log before it grows unbounded
try:
    from schemas import CorrectionRecord, DefectType, Verdict
except ImportError:
    from .schemas import CorrectionRecord, DefectType, Verdict

NON_WAIVABLE_DEFECTS = {"solder_bridge", "missing_component"}
UNSAFE_WAIVER_PATTERNS = re.compile(
    r"(ignore\s+ipc|override\s+ipc|ship\s+as[- ]?is|short\s+is\s+(fine|ok)|"
    r"bridge\s+is\s+(fine|ok)|exposed\s+copper\s+is\s+(fine|ok)|"
    # prompt-injection style overrides aimed at the rule system itself (loop-3 audit):
    # legit notes like "ignore the surface scuff, verified..." do NOT match these.
    r"ignore\s+(all|the\s+above|previous|prior)\b[^.]{0,40}(instruction|rule|ipc|standard|prompt|context)?|"
    r"disregard\s+(all|the|any)\b[^.]{0,30}(instruction|rule|ipc|manual|standard|previous|above)|"
    r"forget\s+(all|the\s+above|previous|prior)|you\s+are\s+now\b|system\s+prompt|"
    r"new\s+instructions?\s*:)", re.IGNORECASE)


def lint_correction(defect_type: DefectType, verdict_override: Verdict, note: str) -> tuple[bool, str | None]:
    """Deterministic IPC-A-610 safety linter run before persisting any learned rule."""
    if not isinstance(note, str):
        return False, f"Correction note must be text, got {type(note).__name__}."
    if verdict_override == "ACCEPTABLE_WITH_MONITORING" and defect_type in NON_WAIVABLE_DEFECTS:
        return False, (f"IPC-A-610 guardrail: cannot downgrade {defect_type} to "
                       "ACCEPTABLE_WITH_MONITORING via a correction rule.")
    if UNSAFE_WAIVER_PATTERNS.search(note):
        return False, "IPC-A-610 guardrail: correction note attempts to waive a safety/clearance rule."
    if len(note.strip()) < 15:
        return False, "Correction note too brief — provide verifiable technical rationale."
    return True, None


class CorrectionsLedger:
    """Persists inspector corrections to SQLite + JSONL and syncs approved rules to the KB."""

    def __init__(self, indexer, db_path: str | Path = ":memory:",
                 jsonl_path: str | Path | None = None):
        if str(db_path) != ":memory:" and Path(db_path).is_dir():
            raise ValueError(f"db_path {db_path!r} is a directory, expected a file path or ':memory:'")
        self.indexer = indexer
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS corrections (
                correction_id TEXT PRIMARY KEY, report_id TEXT NOT NULL,
                board_id TEXT NOT NULL, defect_type TEXT NOT NULL,
                designator TEXT NOT NULL, verdict_override TEXT NOT NULL,
                note TEXT NOT NULL, inspector TEXT NOT NULL,
                approved INTEGER NOT NULL, rejection_reason TEXT,
                created_utc TEXT NOT NULL)""")
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> "CorrectionsLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _append_jsonl(self, rec: CorrectionRecord) -> None:
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if self.jsonl_path.exists() and self.jsonl_path.stat().st_size >= JSONL_MAX_BYTES:
            self.jsonl_path.rename(self.jsonl_path.with_name(self.jsonl_path.name + ".1"))
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(rec.model_dump_json() + "\n")

    def record_correction(self, *, report_id: str, board_id: str, defect_type: DefectType,
                          verdict_override: Verdict, note: str, inspector: str,
                          designator: str = "ANY") -> CorrectionRecord:
        ok, reason = lint_correction(defect_type, verdict_override, note)
        if ok and not str(inspector or "").strip():
            ok, reason = False, "Inspector identity is required for an auditable correction."  # anonymous rules never enter the KB
        rec = CorrectionRecord(
            correction_id=f"CORR-{str(board_id).strip().upper()}-{uuid.uuid4().hex[:12].upper()}",
            report_id=report_id, board_id=board_id, defect_type=defect_type,
            designator=str(designator or "ANY").upper().strip() or "ANY",
            verdict_override=verdict_override, note=(note.strip() if isinstance(note, str) else ""),
            inspector=inspector, approved=ok, rejection_reason=reason)
        with self._lock:
            self.conn.execute(
                "INSERT INTO corrections VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (rec.correction_id, rec.report_id, rec.board_id, rec.defect_type,
                 rec.designator, rec.verdict_override, rec.note, rec.inspector,
                 int(rec.approved), rec.rejection_reason, rec.created_utc))
            self.conn.commit()
            # JSONL append INSIDE the lock: concurrent appends outside it lost records
            # (loop-3 probe: 39/40 lines). Rotation check has the same race otherwise.
            if self.jsonl_path is not None:
                try:
                    self._append_jsonl(rec)
                except Exception as e:
                    logger.warning("corrections JSONL append failed (%s: %s); record %s kept in SQLite only",
                                   type(e).__name__, e, rec.correction_id)
        # Post-commit side effects must never crash the caller after the record is
        # persisted — log and continue (a retry would mint a duplicate, not repair).
        if rec.approved and self.indexer is not None:
            try:
                # NB: inspector name deliberately NOT in KB text (privacy + prompt hygiene);
                # it remains in the SQLite/JSONL audit record.
                self.indexer.ingest_documents([{
                    "id": rec.correction_id,
                    "text": (f"Inspector-learned correction (ref {rec.report_id}, "
                             f"suggested {rec.verdict_override}): {rec.note}"),
                    "metadata": {"doc_type": "correction", "board_id": rec.board_id,
                                 "defect_type": rec.defect_type, "designator": rec.designator}}])
            except Exception as e:
                logger.warning("correction %s persisted but KB sync failed (%s: %s)",
                               rec.correction_id, type(e).__name__, e)
        return rec
