"""SPC tracker: SQLite inspection log + sliding-window drift alerts + heatmap.

Replaces a static "any repair log exists" alert with genuine recurrence
monitoring: the same (designator, defect_type) on >=threshold distinct boards
within the last N boards / T minutes attaches a real line_alert to the report.
Stdlib sqlite3 only — core deps stay pydantic-only.
"""
import logging, sqlite3, threading, time
from pathlib import Path

logger = logging.getLogger(__name__)
try:
    from schemas import DefectFinding, SPCAlert
except ImportError:
    from .schemas import DefectFinding, SPCAlert


class SPCTracker:
    """Logs inspection events to SQLite, triggers sliding-window SPC alerts, exports heatmaps."""

    def __init__(self, db_path: str | Path = ":memory:", threshold: int = 3,
                 window_boards: int = 20, window_minutes: int = 60):
        if threshold < 1:
            raise ValueError(f"threshold must be >= 1, got {threshold}")
        if window_boards < 1:
            raise ValueError(f"window_boards must be >= 1, got {window_boards} "
                             "(0 would silently disable every SPC alert)")
        if window_minutes < 1:
            raise ValueError(f"window_minutes must be >= 1, got {window_minutes} "
                             "(0-window can never accumulate cross-board recurrence)")
        if str(db_path) != ":memory:" and Path(db_path).is_dir():
            raise ValueError(f"db_path {db_path!r} is a directory, expected a file path or ':memory:'")
        self.threshold = threshold
        self.window_boards = window_boards
        self.window_minutes = window_minutes
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")  # gentler concurrent-reader behaviour (no-op for :memory:)
        except sqlite3.Error:
            pass
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id TEXT PRIMARY KEY,
                board_id TEXT NOT NULL,
                board_serial TEXT,
                ts_epoch REAL NOT NULL
            )""")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS defect_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id TEXT NOT NULL,
                board_id TEXT NOT NULL,
                designator TEXT NOT NULL,
                defect_type TEXT NOT NULL,
                cv_class TEXT,
                disposition TEXT,
                x_mm REAL,
                y_mm REAL,
                ts_epoch REAL NOT NULL
            )""")
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> "SPCTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def record_and_check(self, inspection_id: str, board_id: str,
                         board_serial: str | None, findings: list[DefectFinding],
                         now_epoch: float | None = None) -> list[SPCAlert]:
        now = now_epoch if now_epoch is not None else time.time()
        with self._lock:
            return self._record_and_check_locked(inspection_id, board_id, board_serial, findings, now)

    def _record_and_check_locked(self, inspection_id, board_id, board_serial, findings, now) -> list[SPCAlert]:
        board_id = str(board_id).strip().upper()
        # Idempotent replay: re-recording the same inspection must not duplicate events
        # or crash on the PRIMARY KEY (retries are normal at line/api boundaries).
        if self.conn.execute("SELECT 1 FROM inspections WHERE inspection_id=?",
                             (inspection_id,)).fetchone():
            logger.warning("SPC: duplicate inspection_id %r ignored (idempotent replay)", inspection_id)
            return []
        self.conn.execute(
            "INSERT INTO inspections VALUES (?, ?, ?, ?)",
            (inspection_id, board_id, board_serial, now))
        seen_keys = set()
        for f in findings:
            des = (f.detection.nearest_silkscreen or "UNKNOWN").upper()
            x_mm, y_mm = f.board_xy_mm if f.board_xy_mm else (None, None)
            self.conn.execute(
                "INSERT INTO defect_events (inspection_id, board_id, designator, defect_type, "
                "cv_class, disposition, x_mm, y_mm, ts_epoch) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (inspection_id, board_id, des, f.detection.defect_type,
                 f.detection.cv_class, f.report.disposition, x_mm, y_mm, now))
            seen_keys.add((des, f.detection.defect_type))
        self.conn.commit()
        cutoff = now - self.window_minutes * 60
        recent_ids = [r[0] for r in self.conn.execute(
            "SELECT inspection_id FROM inspections WHERE board_id=? "
            "ORDER BY ts_epoch DESC LIMIT ?", (board_id, self.window_boards)).fetchall()]
        alerts: list[SPCAlert] = []
        if not recent_ids:
            return alerts
        placeholders = ",".join("?" for _ in recent_ids)
        for des, dtype in sorted(seen_keys):
            # Window = INTERSECTION (within last N inspections AND within T minutes),
            # matching the alert message; the old OR union inflated counts with stale
            # events that satisfied only one criterion.
            count = self.conn.execute(
                f"SELECT COUNT(DISTINCT inspection_id) FROM defect_events "
                f"WHERE board_id=? AND designator=? AND defect_type=? "
                f"AND ts_epoch >= ? AND inspection_id IN ({placeholders})",
                [board_id, des, dtype, cutoff, *recent_ids]).fetchone()[0]
            if count >= self.threshold:
                alerts.append(SPCAlert(
                    board_id=board_id, designator=des, defect_type=dtype,
                    occurrences=count, window_boards=self.window_boards,
                    window_minutes=self.window_minutes,
                    message=(f"SPC drift alert: {dtype} at {des} occurred on {count} inspections "
                             f"within last {self.window_boards} inspections / {self.window_minutes}m "
                             "— inspect stencil/feeder/handling.")))
        return alerts

    def export_heatmap(self, board_id: str, bin_mm: float = 2.0) -> list[dict]:
        """Aggregates defect coordinates into spatial bins for golden-board overlay."""
        if bin_mm <= 0:
            raise ValueError(f"bin_mm must be > 0, got {bin_mm}")
        board_id = str(board_id).strip().upper()
        with self._lock:
            rows = self.conn.execute(
                "SELECT x_mm, y_mm, defect_type FROM defect_events "
                "WHERE board_id=? AND x_mm IS NOT NULL AND y_mm IS NOT NULL", (board_id,)).fetchall()
        bins: dict[tuple[float, float, str], int] = {}
        for x, y, dtype in rows:
            bx, by = round(round(x / bin_mm) * bin_mm, 2), round(round(y / bin_mm) * bin_mm, 2)
            bins[(bx, by, dtype)] = bins.get((bx, by, dtype), 0) + 1
        return [{"x_mm": bx, "y_mm": by, "defect_type": dtype, "count": c}
                for (bx, by, dtype), c in sorted(bins.items(), key=lambda kv: kv[1], reverse=True)]
