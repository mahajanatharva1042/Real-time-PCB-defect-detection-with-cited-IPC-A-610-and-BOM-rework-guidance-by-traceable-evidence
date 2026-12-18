"""Document ingestion: real files -> KB chunks for PCBKnowledgeIndexer.ingest_documents().

Chunking rule (docs/06 §6): one component / one rule / one incident per chunk —
retrieval metadata filters are only useful if chunks are atomic.
  * BOM CSV   -> one `bom` chunk per designator (row may list several, e.g. "R1, R2")
  * PDF/text  -> `ipc_rule`/`repair_log`/`correction` chunks of <= ~1200 chars,
                 split on paragraph boundaries (pypdf lazy-imported for PDFs)
docs/06 §6 status: BOM CSV + PDF/text ingestion implemented; log-export ingestion
reuses docs_from_text with doc_type="repair_log".
"""
import csv, re, warnings
from pathlib import Path

_DESIGNATOR_COLS = ("designator", "designators", "ref", "reference", "refdes", "ref_des")
_SPLIT_DES = re.compile(r"[\s,;]+")


def _meta(doc_type, board_id, defect_type, designator):
    # Normalized here (and again at KBDocument validation) so stored metadata always
    # matches the retriever's exact-match filters regardless of caller casing.
    return {"doc_type": str(doc_type).strip().lower(),
            "board_id": str(board_id).strip().upper(),
            "defect_type": str(defect_type).strip().lower(),
            "designator": str(designator).strip().upper()}


def _reject_duplicate_headers(fieldnames, path) -> None:
    """Duplicate CSV headers silently overwrite earlier columns in DictReader rows."""
    seen: dict[str, str] = {}
    for c in fieldnames:
        if c is None:
            continue
        key = c.strip().lower()
        if key in seen:
            raise ValueError(f"{path}: duplicate CSV header {c!r} (also seen as {seen[key]!r})")
        seen[key] = c


def docs_from_bom_csv(path, board_id: str) -> list[dict]:
    """BOM CSV (header row required, column names case-insensitive) -> bom chunks."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        _reject_duplicate_headers(reader.fieldnames, path)
        des_col = next((c for c in reader.fieldnames
                        if c.strip().lower() in _DESIGNATOR_COLS), None)
        if des_col is None:
            raise ValueError(f"{path}: no designator column (looked for {_DESIGNATOR_COLS})")
        docs, seen_designators = [], set()
        for row in reader:
            raw = (row.get(des_col) or "").strip()
            if not raw:
                continue
            cells = []
            for k, v in row.items():
                val = " ".join(v) if isinstance(v, list) else (v or "")
                if k != des_col and str(val).strip():
                    cells.append(f"{(k or 'extra').strip()}: {str(val).strip()}")
            detail = "; ".join(cells)
            for des in (d.strip().upper() for d in _SPLIT_DES.split(raw) if d.strip()):
                if des in seen_designators:
                    warnings.warn(f"{path}: duplicate designator {des!r} skipped (first row wins; "
                                  "duplicate doc id would silently overwrite at upsert)", stacklevel=2)
                    continue
                seen_designators.add(des)
                docs.append({
                    "id": f"BOM-{board_id}-{des}",
                    "text": f"Designator {des}. {detail}." if detail else f"Designator {des}.",
                    "metadata": _meta("bom", board_id, "any", des),
                })
        return docs


def _paragraph_chunks(text: str, max_chars: int) -> list[str]:
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    chunks, cur = [], ""
    for p in (p for p in paras if p):
        if cur and len(cur) + len(p) + 1 > max_chars:
            chunks.append(cur); cur = p
        else:
            cur = f"{cur} {p}".strip()
        while len(cur) > max_chars:  # single over-long paragraph: hard-split
            chunks.append(cur[:max_chars]); cur = cur[max_chars:].strip()
    if cur:
        chunks.append(cur)
    return chunks


def docs_from_text(text: str, *, source_id: str, doc_type: str, board_id: str,
                   defect_type: str, designator: str = "ALL",
                   max_chars: int = 1200) -> list[dict]:
    """Plain text (IPC excerpts, repair-log exports, correction notes) -> chunks."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars} (0/negative would loop forever in chunking)")
    docs = [{"id": f"{source_id}-{i:03d}", "text": c,
             "metadata": _meta(doc_type, board_id, defect_type, designator)}
            for i, c in enumerate(_paragraph_chunks(text, max_chars), 1)]
    if not docs:
        warnings.warn(f"docs_from_text({source_id!r}): empty text produced no chunks", stacklevel=2)
    return docs


def docs_from_pdf(path, *, source_id: str, doc_type: str, board_id: str,
                  defect_type: str, designator: str = "ALL", max_chars: int = 1200) -> list[dict]:
    """PDF (datasheet/IPC excerpt) -> chunks via pypdf (lazy; core stays pydantic-only)."""
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise ImportError("PDF ingestion needs pypdf: pip install pypdf") from e
    try:
        text = "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    except Exception as e:  # corrupt/encrypted PDF: fail with context, not a raw pypdf traceback
        raise ValueError(f"Could not read PDF {path!r}: {type(e).__name__}: {e}") from e
    return docs_from_text(text, source_id=source_id, doc_type=doc_type, board_id=board_id,
                          defect_type=defect_type, designator=designator, max_chars=max_chars)


def docs_from_file(path, *, board_id: str, source_id: str | None = None,
                   doc_type: str = "ipc_rule", defect_type: str = "solder_bridge",
                   designator: str = "ALL") -> list[dict]:
    """Dispatch on suffix: .csv -> BOM chunks; .pdf/.txt/.md -> text chunks."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return docs_from_bom_csv(path, board_id)
    sid = source_id or path.stem.upper().replace("-", "_")
    if path.suffix.lower() == ".pdf":
        return docs_from_pdf(path, source_id=sid, doc_type=doc_type, board_id=board_id,
                             defect_type=defect_type, designator=designator)
    return docs_from_text(path.read_text(encoding="utf-8", errors="ignore"), source_id=sid,
                          doc_type=doc_type, board_id=board_id,
                          defect_type=defect_type, designator=designator)


# --- CPL (pick-and-place) ingestion: KiCad / Altium / JLCPCB coordinate files ---
_X_COLS = ("mid x", "posx", "pos x", "center-x(mm)", "center-x", "x_mm", "x")
_Y_COLS = ("mid y", "posy", "pos y", "center-y(mm)", "center-y", "y_mm", "y")
_LAYER_COLS = ("layer", "side")
_ROT_COLS = ("rotation", "rot")
_NUM_RE = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_UNIT_SUFFIXES = ("", "mm", "mil", "mils", "in", "inch", "inches", '"', "deg", "degree", "degrees", "°")


def _parse_mm(raw) -> float:
    """'42.5mm'->42.5, '12.3 mm'->12.3, '1.0 in'->25.4, '500 mil'->12.7, '1,234.5'->1234.5.

    Thousands separators and scientific notation are honoured; any other trailing
    junk after the number/units is rejected instead of silently truncated.
    """
    s = str(raw or "").strip()
    m = _NUM_RE.search(s)
    if not m:
        raise ValueError(f"Cannot parse coordinate from {raw!r}")
    suffix = s[m.end():].strip().lower().rstrip(".")
    if suffix not in _UNIT_SUFFIXES:
        raise ValueError(f"Unparseable trailing text {suffix!r} in coordinate {raw!r}")
    val = float(m.group(0).replace(",", ""))
    if suffix in ("mil", "mils"):
        return val * 0.0254
    if suffix in ("in", "inch", "inches", '"'):
        return val * 25.4
    return val


def _parse_layer(raw_layer: str, path, lineno: int) -> str:
    low = raw_layer.strip().lower()
    if low.startswith("b") or low in ("bottom", "bot", "back", "underside"):
        return "bottom"
    if low.startswith("t") or low.startswith("f") or low in ("front", "topside"):
        return "top"
    raise ValueError(f"{path}:{lineno}: unknown layer {raw_layer!r} (expected top/bottom)")


def ingest_cpl_csv(path, board_id: str) -> list[dict]:
    """Pick-and-Place CSV -> ComponentPlacement dicts (feed SpatialBOMMapper)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        _reject_duplicate_headers(reader.fieldnames, path)
        norm = {c.strip().lower(): c for c in reader.fieldnames if c}
        des_c = next((norm[k] for k in _DESIGNATOR_COLS if k in norm), None)
        x_c = next((norm[k] for k in _X_COLS if k in norm), None)
        y_c = next((norm[k] for k in _Y_COLS if k in norm), None)
        if not (des_c and x_c and y_c):
            raise ValueError(f"{path}: CPL CSV needs designator, X, and Y columns")
        layer_c = next((norm[k] for k in _LAYER_COLS if k in norm), None)
        rot_c = next((norm[k] for k in _ROT_COLS if k in norm), None)
        if rot_c is None:
            warnings.warn(f"{path}: no rotation column found; rotation_deg defaults to 0.0 for all placements", stacklevel=2)
        placements = []
        for lineno, row in enumerate(reader, start=2):
            des = (row.get(des_c) or "").strip().upper()
            if not des:
                continue
            raw_layer = (row.get(layer_c) or "top").strip().lower() if layer_c else "top"
            try:
                x_mm = _parse_mm(row[x_c]); y_mm = _parse_mm(row[y_c])
                rot = _parse_mm(row.get(rot_c) or "0") if rot_c else 0.0
                layer = _parse_layer(raw_layer, path, lineno)
            except ValueError as e:
                # One bad row must not kill the whole placement file.
                warnings.warn(f"{path}:{lineno}: skipping row for {des!r}: {e}", stacklevel=2)
                continue
            placements.append({
                "board_id": str(board_id).strip().upper(), "designator": des,
                "x_mm": x_mm, "y_mm": y_mm, "layer": layer, "rotation_deg": rot,
            })
        return placements
