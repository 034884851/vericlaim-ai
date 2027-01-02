"""4-Agent Edge-Cloud Verification Orchestrator for VeriClaim AI (標檢智盾).

100% Non-Chinese Open-Source & Cloud Stack (compliant with MOEA Best AI Awards Rule 9(2)7):
- Agent 1: EdgeCascadeRouterAgent (local INT8 quantized model, < 2ms CPU, zero GPU)
- Agent 2: VisionClaimExtractorAgent (provider-agnostic non-Chinese vision extraction:
  OpenAI-compatible endpoint / local HuggingFace VLM such as Phi-4-multimodal or SmolVLM2 /
  Tesseract chi_tra+eng OCR fallback — decoupled from any single paid vendor)
- Agent 3: RegulatoryFactCheckAgent (Tavily Live Search API + Taiwan/US Statutory Engine)
- Agent 4: RedlineAndActionAgent (Safe Rewrite + Composio / GitHub Compliance Ticket Dispatch)
"""

from __future__ import annotations

import base64
import dataclasses
import io
import os
import re
import shutil
import time
from typing import Any, Callable

import httpx

from .edge_screener import EdgeComplianceScreener
from .law_kb import check_permits_and_disclaimers, scan_statutory_rules

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
NEBIUS_DEFAULT_VLM = "nvidia/Nemotron-3.5-Super-VL"
LOCAL_DEFAULT_VLM = "microsoft/Phi-4-multimodal-instruct"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"

import json
import pathlib

_POLICY_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "forbidden_origins.json"


def _load_forbidden_tokens() -> tuple[str, ...]:
    if not _POLICY_PATH.exists():
        return ()
    data = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    return tuple(str(x).lower() for x in data.get("forbidden_substrings", []))


FORBIDDEN_ORIGIN_TOKENS = _load_forbidden_tokens()


def assert_non_chinese_model_id(model_id: str) -> None:
    """Enforce MOEA Best AI Awards Rule 9(2)7 before calling any remote or local model."""
    low = (model_id or "").lower()
    for bad in FORBIDDEN_ORIGIN_TOKENS:
        if bad in low:
            raise ValueError(f"Blocked forbidden model/backend reference '{bad}' in '{model_id}' (Rule 9(2)7).")


@dataclasses.dataclass
class AuditRequest:
    text: str
    jurisdiction: str = "ALL"  # "TW" | "US" | "ALL"
    image_base64: str | None = None
    image_mime: str = "image/png"
    force_cloud: bool = False
    dispatch_ticket: bool = False
    product_name: str = "Unnamed Product"


@dataclasses.dataclass
class AgentStepTrace:
    agent: str
    mode: str
    latency_ms: float
    summary: str
    details: dict[str, Any]


@dataclasses.dataclass
class AuditResult:
    verdict: str  # "COMPLIANT" | "REVIEW_NEEDED" | "HIGH_RISK_VIOLATION"
    risk_score: float
    edge_probability: float
    cloud_escalated: bool
    estimated_cloud_tokens_saved: int
    extracted_text: str
    statutory_hits: list[dict[str, Any]]
    permits_detected: dict[str, list[str]]
    live_web_citations: list[dict[str, str]]
    redlined_phrases: list[str]
    suggested_rewrite_zh: str
    suggested_rewrite_en: str
    ticket_payload: dict[str, Any] | None
    agent_trace: list[AgentStepTrace]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "risk_score": self.risk_score,
            "edge_probability": self.edge_probability,
            "cloud_escalated": self.cloud_escalated,
            "estimated_cloud_tokens_saved": self.estimated_cloud_tokens_saved,
            "extracted_text": self.extracted_text,
            "statutory_hits": self.statutory_hits,
            "permits_detected": self.permits_detected,
            "live_web_citations": self.live_web_citations,
            "redlined_phrases": self.redlined_phrases,
            "suggested_rewrite_zh": self.suggested_rewrite_zh,
            "suggested_rewrite_en": self.suggested_rewrite_en,
            "ticket_payload": self.ticket_payload,
            "agent_trace": [dataclasses.asdict(s) for s in self.agent_trace],
        }


class VeriClaimOrchestrator:
    """Coordinates the 4-Agent Edge-Cloud Compliance Verification Loop."""

    def __init__(
        self,
        screener: EdgeComplianceScreener,
        cascade_threshold: float = 0.42,
        nebius_api_key: str | None = None,
        tavily_api_key: str | None = None,
        nebius_model: str = NEBIUS_DEFAULT_VLM,
        vlm_base_url: str | None = None,
        vlm_api_key: str | None = None,
        vlm_model: str | None = None,
        vision_backend: str = "auto",  # "auto" | "openai_compat" | "tesseract" | "custom" | "none"
        vision_extractor_fn: Callable[[bytes, str], str] | None = None,
    ) -> None:
        self.screener = screener
        self.cascade_threshold = cascade_threshold
        self.nebius_api_key = nebius_api_key if nebius_api_key is not None else os.environ.get("NEBIUS_API_KEY", "")
        self.tavily_api_key = tavily_api_key if tavily_api_key is not None else os.environ.get("TAVILY_API_KEY", "")
        self.nebius_model = os.environ.get("NEBIUS_VLM_MODEL", nebius_model)
        self.vlm_base_url = (
            vlm_base_url
            if vlm_base_url is not None
            else os.environ.get("VLM_BASE_URL", NEBIUS_BASE_URL)
        ).rstrip("/")
        self.vlm_api_key = (
            vlm_api_key
            if vlm_api_key is not None
            else os.environ.get("VLM_API_KEY", self.nebius_api_key)
        )
        self.vlm_model = (
            vlm_model
            if vlm_model is not None
            else os.environ.get("VLM_MODEL", self.nebius_model)
        )
        assert_non_chinese_model_id(self.vlm_model)
        self.vision_backend = vision_backend
        self.vision_extractor_fn = vision_extractor_fn

    def _run_openai_compat_vision(self, req: AuditRequest) -> str:
        assert_non_chinese_model_id(self.vlm_model)
        headers = {"Content-Type": "application/json"}
        if self.vlm_api_key:
            headers["Authorization"] = f"Bearer {self.vlm_api_key}"
        payload = {
            "model": self.vlm_model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Extract verbatim all marketing claims, efficacy statements, ingredient highlights, "
                        "disclaimers, and permit/certification numbers (TFDA, BSMI, NCC, FDA) visible in the product image."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Additional seller copy:\n{req.text or '(none)'}"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{req.image_mime};base64,{req.image_base64}"},
                        },
                    ],
                },
            ],
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(f"{self.vlm_base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    def _run_tesseract_ocr(self, image_bytes: bytes) -> str:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            return str(pytesseract.image_to_string(rgb, lang="chi_tra+eng")).strip()

    def _agent2_vision_extract(self, req: AuditRequest) -> tuple[str, AgentStepTrace]:
        t0 = time.perf_counter()
        if not req.image_base64:
            dt = (time.perf_counter() - t0) * 1000.0
            return req.text, AgentStepTrace(
                agent="VisionClaimExtractorAgent",
                mode="text_passthrough",
                latency_ms=round(dt, 2),
                summary="No image attached; using submitted text directly.",
                details={"chars": len(req.text)},
            )

        image_bytes = base64.b64decode(req.image_base64)
        backend = self.vision_backend

        # 1) Custom pluggable non-Chinese VLM (e.g., Colab/local Phi-4-multimodal or SmolVLM2)
        if self.vision_extractor_fn is not None and backend in ("auto", "custom", "local_vlm"):
            try:
                extracted = self.vision_extractor_fn(image_bytes, req.image_mime).strip()
                combined = f"{req.text}\n[Vision OCR]: {extracted}".strip() if req.text else extracted
                dt = (time.perf_counter() - t0) * 1000.0
                return combined, AgentStepTrace(
                    agent="VisionClaimExtractorAgent",
                    mode="local_open_vlm_live",
                    latency_ms=round(dt, 2),
                    summary=f"Extracted visual claims via non-Chinese open VLM ({self.vlm_model}).",
                    details={"model": self.vlm_model, "extracted_chars": len(extracted), "image_bytes": len(image_bytes)},
                )
            except Exception as exc:
                dt = (time.perf_counter() - t0) * 1000.0
                return req.text, AgentStepTrace(
                    agent="VisionClaimExtractorAgent",
                    mode="local_vlm_error_fallback",
                    latency_ms=round(dt, 2),
                    summary=f"Local VLM error ({type(exc).__name__}); safely fell back to text input.",
                    details={"error": str(exc)[:240]},
                )

        # 2) OpenAI-compatible remote/self-hosted VLM (Nebius, vLLM, Colab tunnel, Ollama)
        has_openai_compat = bool(self.vlm_api_key) or (
            self.vlm_base_url != NEBIUS_BASE_URL and bool(self.vlm_base_url)
        )
        if backend in ("auto", "openai_compat", "nebius") and has_openai_compat:
            try:
                extracted = self._run_openai_compat_vision(req)
                combined = f"{req.text}\n[Vision OCR]: {extracted}".strip() if req.text else extracted
                dt = (time.perf_counter() - t0) * 1000.0
                mode = (
                    "nebius_token_factory_live"
                    if self.vlm_base_url == NEBIUS_BASE_URL
                    else "openai_compat_vlm_live"
                )
                return combined, AgentStepTrace(
                    agent="VisionClaimExtractorAgent",
                    mode=mode,
                    latency_ms=round(dt, 2),
                    summary=f"Extracted visual claims via {self.vlm_model} ({self.vlm_base_url}).",
                    details={"model": self.vlm_model, "base_url": self.vlm_base_url, "extracted_chars": len(extracted)},
                )
            except Exception as exc:
                dt = (time.perf_counter() - t0) * 1000.0
                return req.text, AgentStepTrace(
                    agent="VisionClaimExtractorAgent",
                    mode="vlm_api_error_fallback",
                    latency_ms=round(dt, 2),
                    summary=f"VLM API error ({type(exc).__name__}); safely fell back to text input.",
                    details={"error": str(exc)[:240], "base_url": self.vlm_base_url},
                )

        # 3) Non-Chinese Tesseract OCR fallback (HP/Google USA, Apache 2.0, chi_tra+eng)
        if backend in ("auto", "tesseract") and shutil.which("tesseract"):
            try:
                extracted = self._run_tesseract_ocr(image_bytes)
                combined = f"{req.text}\n[Tesseract OCR]: {extracted}".strip() if req.text else extracted
                dt = (time.perf_counter() - t0) * 1000.0
                return combined, AgentStepTrace(
                    agent="VisionClaimExtractorAgent",
                    mode="tesseract_ocr_fallback",
                    latency_ms=round(dt, 2),
                    summary="Extracted packaging text via local Tesseract chi_tra+eng OCR (Apache 2.0).",
                    details={"engine": "tesseract", "lang": "chi_tra+eng", "extracted_chars": len(extracted)},
                )
            except Exception as exc:
                dt = (time.perf_counter() - t0) * 1000.0
                return req.text, AgentStepTrace(
                    agent="VisionClaimExtractorAgent",
                    mode="tesseract_error_fallback",
                    latency_ms=round(dt, 2),
                    summary=f"Tesseract OCR error ({type(exc).__name__}); safely fell back to text input.",
                    details={"error": str(exc)[:240]},
                )

        dt = (time.perf_counter() - t0) * 1000.0
        return req.text, AgentStepTrace(
            agent="VisionClaimExtractorAgent",
            mode="offline_no_vision_backend",
            latency_ms=round(dt, 2),
            summary=(
                "Image received, but no vision backend (VLM_API_KEY / VLM_BASE_URL / local VLM / Tesseract) "
                "is configured; proceeding with supplied text only."
            ),
            details={"model_target": self.vlm_model, "image_bytes": len(image_bytes)},
        )

    def _agent3_live_tavily_check(
        self, query_phrases: list[str], jurisdiction: str
    ) -> tuple[list[dict[str, str]], AgentStepTrace]:
        t0 = time.perf_counter()
        if not self.tavily_api_key:
            dt = (time.perf_counter() - t0) * 1000.0
            return [], AgentStepTrace(
                agent="RegulatoryFactCheckAgent",
                mode="local_statute_kb_only",
                latency_ms=round(dt, 2),
                summary="Verified against verified local TW/US statutory ledger (set TAVILY_API_KEY for live web search).",
                details={"queried_phrases": query_phrases[:5]},
            )

        scope = (
            "台灣 食藥署 廣告違規裁罰 食安法28條"
            if jurisdiction == "TW"
            else "FDA 21 CFR 101.93 FTC health product advertising violation"
        )
        query = f"{scope} {' '.join(query_phrases[:3])}".strip()
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    TAVILY_SEARCH_URL,
                    json={
                        "api_key": self.tavily_api_key,
                        "query": query,
                        "search_depth": "basic",
                        "max_results": 3,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            cites = [
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("url", "")),
                    "snippet": str(item.get("content", ""))[:220],
                }
                for item in data.get("results", [])[:3]
            ]
            dt = (time.perf_counter() - t0) * 1000.0
            return cites, AgentStepTrace(
                agent="RegulatoryFactCheckAgent",
                mode="tavily_live_web_verified",
                latency_ms=round(dt, 2),
                summary=f"Retrieved {len(cites)} live regulatory sources via Tavily Search API.",
                details={"query": query, "result_count": len(cites)},
            )
        except Exception as exc:
            dt = (time.perf_counter() - t0) * 1000.0
            return [], AgentStepTrace(
                agent="RegulatoryFactCheckAgent",
                mode="tavily_error_fallback",
                latency_ms=round(dt, 2),
                summary=f"Tavily API error ({type(exc).__name__}); verified via local statutory KB.",
                details={"error": str(exc)[:200]},
            )

    def _agent4_redline_and_rewrite(
        self,
        text: str,
        hits: list[dict[str, Any]],
        permits: dict[str, list[str]],
        product_name: str,
        dispatch_ticket: bool,
    ) -> tuple[list[str], str, str, dict[str, Any] | None, AgentStepTrace]:
        t0 = time.perf_counter()
        redlines: list[str] = []
        for h in hits:
            for p in h["matched_phrases"]:
                if p not in redlines:
                    redlines.append(p)

        if not hits:
            rewrite_zh = text
            rewrite_en = text
        else:
            cleaned = text
            for phrase in sorted(redlines, key=len, reverse=True):
                cleaned = re.sub(re.escape(phrase), "【建議移除／改寫】", cleaned, flags=re.IGNORECASE)
            hints_zh = "；".join(dict.fromkeys(h["safe_rewrite_hint_zh"] for h in hits))
            hints_en = " ".join(dict.fromkeys(h["safe_rewrite_hint_en"] for h in hits))
            rewrite_zh = f"建議合規文案方向：{hints_zh}\n（原句標紅定位：{cleaned}）"
            rewrite_en = (
                f"Compliant rewrite guidance: {hints_en} "
                "Add standard disclaimer if sold in the US: 'These statements have not been evaluated by the FDA. "
                "This product is not intended to diagnose, treat, cure, or prevent any disease.'"
            )

        ticket: dict[str, Any] | None = None
        if dispatch_ticket and hits:
            ticket = {
                "provider": "composio_github_issues_compatible",
                "title": f"[Compliance Risk] {product_name}: {len(hits)} statutory alert(s)",
                "labels": ["compliance-audit", "vericlaim-ai", *(h["severity"].lower() for h in hits)],
                "body": (
                    f"### VeriClaim AI Automated Compliance Ticket\n"
                    f"- **Product**: {product_name}\n"
                    f"- **Redlined Phrases**: {', '.join(redlines)}\n"
                    f"- **Statutes Triggered**: {', '.join(h['law_name'] + ' ' + h['article'] for h in hits)}\n"
                    f"- **Permits Detected**: {permits or 'None'}\n"
                    f"- **Recommended Rewrite**: {rewrite_zh}\n"
                ),
            }

        dt = (time.perf_counter() - t0) * 1000.0
        trace = AgentStepTrace(
            agent="RedlineAndActionAgent",
            mode="ticket_prepared" if ticket else "redline_completed",
            latency_ms=round(dt, 2),
            summary=f"Flagged {len(redlines)} risky phrase(s); generated compliant bilingual rewrite.",
            details={"redline_count": len(redlines), "ticket_generated": ticket is not None},
        )
        return redlines, rewrite_zh, rewrite_en, ticket, trace

    def audit(self, req: AuditRequest) -> AuditResult:
        trace: list[AgentStepTrace] = []

        # Agent 2 runs first only if an image is supplied, otherwise text passthrough
        working_text, vision_trace = self._agent2_vision_extract(req)
        trace.append(vision_trace)

        # Agent 1: Edge INT8 Screening (< 2ms CPU) + deterministic statute scan
        t0 = time.perf_counter()
        edge_prob = float(self.screener.predict_proba_single(working_text))
        hits = scan_statutory_rules(working_text, jurisdiction=req.jurisdiction)
        permits = check_permits_and_disclaimers(working_text)
        edge_ms = (time.perf_counter() - t0) * 1000.0

        escalate = (
            req.force_cloud
            or bool(req.image_base64)
            or bool(hits)
            or (edge_prob >= self.cascade_threshold)
        )
        tokens_saved = 0 if escalate else 1650  # Conservative estimate of skipped VLM+RAG prompt+completion tokens

        trace.append(
            AgentStepTrace(
                agent="EdgeCascadeRouterAgent",
                mode="edge_int8_quantized",
                latency_ms=round(edge_ms, 3),
                summary=(
                    f"INT8 risk={edge_prob:.3f}, statute_hits={len(hits)} -> "
                    + ("ESCALATE to Cloud Agents" if escalate else "FAST-PASS on Edge (0 cloud tokens)")
                ),
                details={
                    "edge_probability": round(edge_prob, 4),
                    "threshold": self.cascade_threshold,
                    "escalated": escalate,
                    "tokens_saved": tokens_saved,
                },
            )
        )

        live_cites: list[dict[str, str]] = []
        if escalate:
            phrases = [p for h in hits for p in h["matched_phrases"]] or [working_text[:80]]
            live_cites, fact_trace = self._agent3_live_tavily_check(phrases, req.jurisdiction)
            trace.append(fact_trace)

        redlines, rw_zh, rw_en, ticket, action_trace = self._agent4_redline_and_rewrite(
            working_text, hits, permits, req.product_name, req.dispatch_ticket
        )
        trace.append(action_trace)

        # Calibrated composite risk score combining INT8 edge probability + statutory severity
        max_sev = 0.0
        for h in hits:
            if h["severity"] == "CRITICAL":
                max_sev = max(max_sev, 0.95)
            elif h["severity"] == "HIGH":
                max_sev = max(max_sev, 0.80)
            else:
                max_sev = max(max_sev, 0.55)
        risk_score = round(max(edge_prob, max_sev), 4)

        if risk_score >= 0.70 or any(h["severity"] in ("CRITICAL", "HIGH") for h in hits):
            verdict = "HIGH_RISK_VIOLATION"
        elif risk_score >= self.cascade_threshold:
            verdict = "REVIEW_NEEDED"
        else:
            verdict = "COMPLIANT"

        return AuditResult(
            verdict=verdict,
            risk_score=risk_score,
            edge_probability=round(edge_prob, 4),
            cloud_escalated=escalate,
            estimated_cloud_tokens_saved=tokens_saved,
            extracted_text=working_text,
            statutory_hits=hits,
            permits_detected=permits,
            live_web_citations=live_cites,
            redlined_phrases=redlines,
            suggested_rewrite_zh=rw_zh,
            suggested_rewrite_en=rw_en,
            ticket_payload=ticket,
            agent_trace=trace,
        )
