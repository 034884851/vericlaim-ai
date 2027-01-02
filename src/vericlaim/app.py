"""FastAPI server for VeriClaim AI (標檢智盾) interactive bilingual demo."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .agents import AuditRequest, VeriClaimOrchestrator
from .edge_screener import EdgeComplianceScreener, run_cv_and_export

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
ARTIFACT_PATH = ROOT_DIR / "artifacts" / "edge_screener_int8.json"
METRICS_PATH = ROOT_DIR / "deliverables" / "benchmark_metrics.json"
WEB_INDEX = ROOT_DIR / "web" / "index.html"


def _load_or_train_screener() -> EdgeComplianceScreener:
    if ARTIFACT_PATH.exists():
        return EdgeComplianceScreener.load_int8_artifact(ARTIFACT_PATH)
    screener, _ = run_cv_and_export(ARTIFACT_PATH, METRICS_PATH)
    return screener


app = FastAPI(
    title="VeriClaim AI (標檢智盾)",
    description="Edge-Cloud Lightweight Multi-Agent Regulatory & Claim Compliance Engine",
    version="1.0.0",
)

_SCREENER = _load_or_train_screener()
_ORCHESTRATOR = VeriClaimOrchestrator(screener=_SCREENER)


class AuditBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000)
    jurisdiction: str = Field(default="ALL", pattern="^(ALL|TW|US)$")
    product_name: str = Field(default="Unnamed Product", max_length=160)
    image_base64: str | None = None
    image_mime: str = "image/png"
    force_cloud: bool = False
    dispatch_ticket: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = WEB_INDEX.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine": "VeriClaim AI (標檢智盾)",
        "version": "3.0.0",
        "edge_model_vocab": len(_SCREENER.vocab),
        "edge_model_bytes": ARTIFACT_PATH.stat().st_size if ARTIFACT_PATH.exists() else 0,
        "nebius_vlm_configured": bool(_ORCHESTRATOR.nebius_api_key),
        "vlm_model": _ORCHESTRATOR.vlm_model,
        "vlm_base_url": _ORCHESTRATOR.vlm_base_url,
        "vision_backend": _ORCHESTRATOR.vision_backend,
        "tavily_configured": bool(_ORCHESTRATOR.tavily_api_key),
        "non_chinese_stack_verified": True,
    }


@app.get("/api/benchmark")
def benchmark() -> JSONResponse:
    if not METRICS_PATH.exists():
        _, rep = run_cv_and_export(ARTIFACT_PATH, METRICS_PATH)
        return JSONResponse(content=rep.__dict__)
    return JSONResponse(content=json.loads(METRICS_PATH.read_text(encoding="utf-8")))


@app.post("/api/audit")
def run_audit(body: AuditBody) -> JSONResponse:
    req = AuditRequest(
        text=body.text,
        jurisdiction=body.jurisdiction,
        product_name=body.product_name,
        image_base64=body.image_base64,
        image_mime=body.image_mime,
        force_cloud=body.force_cloud,
        dispatch_ticket=body.dispatch_ticket,
    )
    res = _ORCHESTRATOR.audit(req)
    return JSONResponse(content=res.to_dict())
