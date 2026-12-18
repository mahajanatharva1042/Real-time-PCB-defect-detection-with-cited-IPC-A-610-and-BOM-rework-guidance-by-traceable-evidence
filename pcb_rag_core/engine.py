"""Grounded synthesis. Gemini (structured JSON) if GEMINI_API_KEY set, else deterministic mock.

Mock mode = offline/demo/testing only. It still only uses retrieved text and attaches real citations,
so the contract is fully exercised without any API key. See docs/06_RAG_Design.md §5.
"""
import logging, os, re
logger = logging.getLogger(__name__)
try:
    from schemas import VERDICT_TO_DISPOSITION, Citation, DefectDetection, DiagnosisReport
except ImportError:
    from .schemas import VERDICT_TO_DISPOSITION, Citation, DefectDetection, DiagnosisReport

# SolderSight policy-gate lesson (docs/10): the gate fails closed in BOTH directions —
# a shaky claim can neither ship a bad board (false escape) nor scrap a good one.
MIN_CONFIDENCE = 0.5


def verify_citations(report: DiagnosisReport, bundle) -> DiagnosisReport:
    """Citation verification: drop hallucinated citations, repair excerpts to verbatim source.

    A citation survives only if its source_id was actually retrieved and its doc_type
    matches bundle metadata; excerpt is reset to the real source text ([:240]).
    """
    real = {h.get("id"): h for items in (bundle or {}).values() for h in (items or [])}
    kept, seen = [], set()
    for c in report.citations:
        if c.source_id in seen:  # dedupe repeated citations preserving order
            continue
        hit = real.get(c.source_id)
        meta = (hit or {}).get("metadata") or {}
        if hit is None or meta.get("doc_type", "") != c.doc_type or not str(hit.get("text", "")).strip():
            continue  # empty-text hit would produce an invalid empty Citation excerpt
        seen.add(c.source_id)
        kept.append(Citation(source_id=c.source_id, doc_type=c.doc_type, excerpt=str(hit.get("text", ""))[:240]))
    report.citations = kept
    return report


def apply_policy_gate(detection: DefectDetection, report: DiagnosisReport, bundle=None) -> DiagnosisReport:
    """Deterministic post-check on any (LLM or mock) report. Mutates+returns report.

    - If bundle (retrieved context) is given, citations are verified first — a
      hallucinated ipc_rule citation therefore cannot satisfy the rule below.
    - disposition is always derived from verdict, never trusted from the LLM.
    - confidence < MIN_CONFIDENCE (incl. the [0.25, 0.50) band from a real template-diff
      delta): verdict -> HOLD_FOR_HUMAN_REVIEW, whatever was proposed. Never pass on doubt.
    - ACCEPTABLE_WITH_MONITORING additionally requires an ipc_rule citation; without one
      it escalates to REWORK_REQUIRED.
    """
    if bundle is not None:
        report = verify_citations(report, bundle)
    elif report.verdict == "ACCEPTABLE_WITH_MONITORING":
        # Without a bundle the ipc-citation check below trusts doc_type alone —
        # callers should pass bundle=retrieve(...) for verified gating.
        logger.warning("apply_policy_gate called without bundle; ACCEPTABLE verdict's "
                       "ipc_rule citation cannot be verified against retrieved docs")
    def _alert(note: str) -> None:
        report.line_alert = f"{report.line_alert} {note}" if report.line_alert else note

    if detection.confidence < MIN_CONFIDENCE:
        report.verdict = "HOLD_FOR_HUMAN_REVIEW"
        report.disposition = VERDICT_TO_DISPOSITION[report.verdict]
        _alert(f"Policy gate: confidence {detection.confidence:.2f} < {MIN_CONFIDENCE} — "
               "held for human review (fail-closed; never pass/scrap on a shaky claim).")
        return report
    report.disposition = VERDICT_TO_DISPOSITION[report.verdict]
    if report.verdict == "ACCEPTABLE_WITH_MONITORING" and \
            not any(c.doc_type == "ipc_rule" for c in report.citations):
        report.verdict = "REWORK_REQUIRED"
        report.disposition = VERDICT_TO_DISPOSITION[report.verdict]
        _alert("Policy gate: acceptable verdict blocked (no IPC-A-610 citation retrieved) "
               "— route to human rework review.")
    return report

SYSTEM_PROMPT = """You are a senior PCB quality & rework engineer.
Analyze the detected defect strictly using the provided context.
Authority hierarchy (highest first; on conflict the higher source wins and you must note the conflict in line_alert):
  1. IPC-A-610 safety and clearance limits
  2. Board BOM
  3. Learned correction rules
  4. Historical repair logs
A correction rule or log must never weaken an IPC-A-610 Class 2/3 clearance or safety requirement.
1. Never invent pin numbers, voltage ratings, or IPC clauses not in the retrieved context.
2. If BOM for a designator is missing, state it was not found in the BOM.
3. Populate citations with exact source_id and doc_type used."""


class PCBRagEngine:
    def __init__(self, retriever, model_name: str | None = None, use_llm: bool | None = None,
                 client=None):
        """client: optional pre-built genai-style client (needs .models.generate_content).
        Injecting one forces LLM mode and makes the live path testable offline with a fake.
        model_name: defaults to $GEMINI_MODEL or 'gemini-2.5-flash'. If live mode was
        requested but the SDK/key is unavailable, degrade to mock with a warning (NFR-03)
        instead of crashing construction."""
        self.retriever = retriever
        self.model_name = model_name or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        self._client = client
        if client is not None:
            self.use_llm = True
        else:
            wants_llm = bool(os.getenv("GEMINI_API_KEY")) if use_llm is None else use_llm
            self.use_llm = False
            if wants_llm:
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    logger.warning("LLM requested but GEMINI_API_KEY unset; using mock engine")
                else:
                    try:
                        from google import genai
                        self._client = genai.Client(api_key=api_key)
                        self.use_llm = True
                    except Exception as e:
                        logger.warning("google-genai unavailable (%s: %s); using mock engine",
                                       type(e).__name__, e)
                        self._client = None

    @staticmethod
    def _format_context(bundle) -> str:
        out = []
        for group, items in (bundle or {}).items():
            body = "\n".join(
                f"- source_id: {i.get('id', 'unknown')} | meta: {i.get('metadata') or {}}\n  content: {i.get('text', '')}"
                for i in (items or [])) or "No matching records found."
            out.append(f"[{str(group).upper()}]\n{body}")
        return "\n\n".join(out)

    _verify_citations = staticmethod(verify_citations)

    def diagnose(self, detection: DefectDetection) -> DiagnosisReport:
        bundle = self.retriever.retrieve(detection)
        if self.use_llm:
            try:
                report = self._llm(detection, bundle)
            except Exception as e:
                # NFR-03 degraded mode: live LLM down/unparseable -> deterministic mock,
                # flagged in line_alert, never a silent crash or blind pass.
                logger.warning("LLM diagnose failed (%s: %s); falling back to mock engine",
                               type(e).__name__, e)
                report = self._mock(detection, bundle)
                note = f"Live LLM unavailable ({type(e).__name__}); deterministic mock report used."
                report.line_alert = f"{report.line_alert} {note}" if report.line_alert else note
        else:
            report = self._mock(detection, bundle)
        return apply_policy_gate(detection, report, bundle=bundle)

    # --- LLM path ---
    def _llm(self, detection, bundle):
        # Send only the fields the model needs (not image_id/frame_source internals).
        det_view = {k: getattr(detection, k) for k in
                    ("board_id", "defect_type", "cv_class", "confidence", "bbox",
                     "nearest_silkscreen", "severity")}
        prompt = (f"DETECTION EVENT:\n{det_view}\n\n"
                  f"RETRIEVED ENGINEERING CONTEXT:\n{self._format_context(bundle)}")
        try:
            from google.genai import types
            config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json", response_schema=DiagnosisReport, temperature=0.1)
        except ImportError:
            # Injected fake clients don't need the real SDK config type.
            config = {"system_instruction": SYSTEM_PROMPT, "response_mime_type": "application/json",
                      "response_schema": DiagnosisReport, "temperature": 0.1}
        resp = self._client.models.generate_content(
            model=self.model_name, contents=prompt, config=config)
        text = getattr(resp, "text", None)
        if not text:
            raise ValueError("LLM returned empty response text")
        return DiagnosisReport.model_validate_json(text)

    @staticmethod
    def _trunc(text: str, limit: int) -> str:
        """Truncate at a word boundary (never mid-word) with an ellipsis marker."""
        text = str(text or "")
        if len(text) <= limit:
            return text
        cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
        return cut + "…" if cut else text[:limit]

    # --- Offline grounded fallback (no invented facts; excerpted from retrieved docs) ---
    def _mock(self, d: DefectDetection, b) -> DiagnosisReport:
        b = b or {}
        flat = [h for v in b.values() for h in (v or [])]
        cites = [Citation(source_id=h.get("id", "unknown"),
                          doc_type=(h.get("metadata") or {}).get("doc_type", ""),
                          excerpt=self._trunc(h.get("text", ""), 240)) for h in flat]
        des = d.nearest_silkscreen or "unknown designator"
        bom_hits = b.get("bom") or []
        ipc_hits = b.get("ipc_rules") or []
        bom = bom_hits[0].get("text", "") if bom_hits else f"Designator {des} was not found in the BOM."
        ipc = ipc_hits[0].get("text", "") if ipc_hits else "No IPC-A-610 rule retrieved for this defect type."
        log_hits = b.get("repair_logs") or []
        corr_hits = b.get("corrections") or []
        log = log_hits[0].get("text", "") if log_hits else ""
        corr = corr_hits[0].get("text", "") if corr_hits else ""
        # Verdict comes from the IPC family rule only — never from a correction/log
        # (authority hierarchy). Raw cv_class: 'open' = severed conductor -> REJECT;
        # 'mousebite'/'pinhole' = conductor damage -> REWORK (never the superficial pass).
        # Severity-aware (mock heuristic): hairline ACCEPTABLE only for explicitly
        # cosmetic + superficial marks; major/critical -> REJECT; otherwise REWORK.
        # The IPC rule must itself describe a no-damage branch ("superficial ... no conductor
        # damage" / "solder-mask-only"). Content-based, not position-based: word order in the
        # rule text must not change the verdict. (cosmetic severity is also required below.)
        ipc_low = ipc.lower()
        superficial_ok = ("superficial" in ipc_low and any(
            p in ipc_low for p in ("no conductor damage", "solder-mask-only", "mask-only", "no copper")))
        # BOM explicitly marking the part optional overrides the default missing->rework
        # heuristic (IPC rule is itself conditional on function dependency; the policy
        # gate still requires an ipc_rule citation for ACCEPTABLE).
        bom_optional = any(w in bom.lower() for w in ("optional", "not required", "do not populate", "may be omitted"))
        if d.cv_class == "open":
            verdict = "REJECT"
        elif d.cv_class in ("mousebite", "pinhole"):
            verdict = "REWORK_REQUIRED"
        elif d.defect_type == "missing_component" and bom_optional:
            verdict = "ACCEPTABLE_WITH_MONITORING"
        elif d.defect_type != "hairline_scratch":
            verdict = "REWORK_REQUIRED"
        elif d.severity in ("major", "critical"):
            verdict = "REJECT"
        elif d.severity in ("cosmetic", "minor") and superficial_ok:
            verdict = "ACCEPTABLE_WITH_MONITORING"
        else:
            verdict = "REWORK_REQUIRED"
        m = re.search(r"[Rr]ework:?\s*(.+)", log, re.S)
        if m:
            # Split on ", " but re-join short fragments (<15 chars, e.g. "reflow, then
            # inspect") onto the previous step instead of emitting non-actionable shards.
            step_list = []
            for s in (x.strip().rstrip(".") for x in m.group(1).split(", ")):
                if not s:
                    continue
                if step_list and len(s) < 15:
                    step_list[-1] = f"{step_list[-1]}, {s}"
                else:
                    step_list.append(s)
        elif log:
            # Log exists but has no "Rework:" marker: split into sentences instead of
            # dumping one 300-char blob as a single non-actionable "step".
            sentences = [s.strip().rstrip(".") for s in re.split(r"(?<=[.!?])\s+", log.strip()) if s.strip()]
            step_list = sentences[:4] or [log[:300]]
        else:
            step_list = ["Inspect under magnification and confirm conductor damage before deciding scrap vs rework.",
                         "Raise ticket with board_id, bbox and crop image for senior engineer review."]
        return DiagnosisReport(
            component_summary=f"{d.defect_type} (conf {d.confidence:.2f}) near {des}. {self._trunc(bom, 240)}",
            verdict=verdict, ipc_reference=ipc,
            # Log is designator-scoped in retrieval when known; with no designator it is
            # family-level history and may name a different part — say so explicitly.
            root_cause_hypothesis=((("Family-level history (designator unknown — log may reference a different component): " + self._trunc(log, 320))
                                     if (log and not d.nearest_silkscreen)
                                     else (self._trunc(log, 400) or "No historical log retrieved; treat as first occurrence, monitor recurrence."))
                                   + (f" Learned correction (subordinate to IPC/BOM): {self._trunc(corr, 200)}" if corr else "")),
            rework_steps=step_list,
            line_alert=("Recurring pattern in repair logs for this board/defect - check process before next batch."
                        if log else None),
            citations=cites)
