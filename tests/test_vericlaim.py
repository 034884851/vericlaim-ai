"""Verification suite for VeriClaim AI (標檢智盾)."""

from __future__ import annotations

import pathlib
import sys

from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vericlaim.agents import AuditRequest, VeriClaimOrchestrator
from vericlaim.edge_screener import EdgeComplianceScreener, run_cv_and_export
from vericlaim.law_kb import build_curated_dataset, check_permits_and_disclaimers, scan_statutory_rules


def test_dataset_balanced_and_bilingual() -> None:
    rows = build_curated_dataset()
    assert len(rows) == 160
    assert sum(1 for r in rows if r["label"] == 1 and r["lang"] == "zh") == 40
    assert sum(1 for r in rows if r["label"] == 1 and r["lang"] == "en") == 40
    assert sum(1 for r in rows if r["label"] == 0 and r["lang"] == "zh") == 40
    assert sum(1 for r in rows if r["label"] == 0 and r["lang"] == "en") == 40


def test_edge_int8_cv_fidelity_size_and_latency(tmp_path: pathlib.Path) -> None:
    art = tmp_path / "edge_int8.json"
    met = tmp_path / "metrics.json"
    screener, rep = run_cv_and_export(art, met, n_splits=5)

    assert rep.n_samples == 160
    assert rep.int8_cv_auc >= 0.90, f"INT8 CV AUC too low: {rep.int8_cv_auc}"
    assert rep.int8_cv_f1 >= 0.85, f"INT8 CV F1 too low: {rep.int8_cv_f1}"
    assert abs(rep.quantization_auc_delta) < 0.02, f"INT8 quantization drift too large: {rep.quantization_auc_delta}"
    assert rep.int8_model_bytes < 120_000, f"Edge model too large: {rep.int8_model_bytes}"
    assert rep.compression_ratio > 1.2
    assert rep.avg_edge_latency_ms < 10.0

    # Reload from disk and verify bit-identical prediction
    reloaded = EdgeComplianceScreener.load_int8_artifact(art)
    sample = "本產品經證實可抗癌並治癒糖尿病"
    assert abs(screener.predict_proba_single(sample) - reloaded.predict_proba_single(sample)) < 1e-6


def test_statutory_rules_and_permit_detection() -> None:
    tw_hits = scan_statutory_rules("每日兩顆降血糖治癒糖尿病，7天瘦5公斤", jurisdiction="TW")
    ids = {h["rule_id"] for h in tw_hits}
    assert "TW_FOOD_ART28_MEDICAL" in ids
    assert "TW_FOOD_ART28_EXAGGERATED" in ids

    us_hits = scan_statutory_rules("Miracle formula cures cancer and lowers blood sugar.", jurisdiction="US")
    us_ids = {h["rule_id"] for h in us_hits}
    assert "US_FDA_DISEASE_CLAIM" in us_ids
    assert "US_FTC_DECEPTIVE_SUBSTANTIATION" in us_ids

    permits = check_permits_and_disclaimers("本品具衛部健食字第 A00412 號與 BSMI R3B128 認證")
    assert "TW_HEALTH_FOOD_PERMIT" in permits
    assert "TW_BSMI_ID" in permits


def test_4agent_cascade_fast_pass_and_escalation(tmp_path: pathlib.Path) -> None:
    screener, _ = run_cv_and_export(tmp_path / "m.json", tmp_path / "r.json")
    orch = VeriClaimOrchestrator(screener=screener, nebius_api_key="", tavily_api_key="")

    # Safe compliant claim should fast-pass on edge with 0 cloud escalation
    safe_res = orch.audit(
        AuditRequest(
            text="本產品嚴選專利游離型葉黃素與玉米黃素，作為日常營養補給，幫助維持晶亮健康。",
            jurisdiction="TW",
        )
    )
    assert safe_res.verdict == "COMPLIANT"
    assert safe_res.cloud_escalated is False
    assert safe_res.estimated_cloud_tokens_saved > 0

    # High-risk medical claim must escalate, cite Food Safety Act Art. 28, and build ticket
    risk_res = orch.audit(
        AuditRequest(
            text="苦瓜胜肽強效配方，每日兩顆穩定降血糖、治癒糖尿病，7天瘦5公斤！",
            jurisdiction="TW",
            product_name="Test Peptide",
            dispatch_ticket=True,
        )
    )
    assert risk_res.verdict == "HIGH_RISK_VIOLATION"
    assert risk_res.cloud_escalated is True
    assert risk_res.estimated_cloud_tokens_saved == 0
    assert len(risk_res.statutory_hits) >= 2
    assert risk_res.ticket_payload is not None
    assert "Test Peptide" in risk_res.ticket_payload["title"]


def test_fastapi_endpoints() -> None:
    from vericlaim.app import app

    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["non_chinese_stack_verified"] is True

    b = client.get("/api/benchmark")
    assert b.status_code == 200
    assert b.json()["int8_cv_auc"] >= 0.90

    a = client.post(
        "/api/audit",
        json={"text": "本精華液3天見效治療青春痘並根治濕疹", "jurisdiction": "TW", "product_name": "Demo Gel"},
    )
    assert a.status_code == 200
    data = a.json()
    assert data["verdict"] == "HIGH_RISK_VIOLATION"
    assert any(h["rule_id"] == "TW_COSMETIC_ART10_MEDICAL" for h in data["statutory_hits"])


def test_zero_chinese_software_rule_compliance() -> None:
    """Enforce MOEA Best AI Awards Rule 9(2)7: zero Chinese-developed models/SDKs."""
    forbidden = ("qwen", "deepseek", "zhipu", "glm-", "baichuan", "ernie", "paddleocr", "dashscope", "modelscope")
    for py_file in (ROOT / "src").rglob("*.py"):
        low = py_file.read_text(encoding="utf-8").lower()
        for bad in forbidden:
            assert bad not in low, f"Forbidden Chinese software reference '{bad}' in {py_file}"


def test_browser_js_int8_numerical_parity(tmp_path: pathlib.Path) -> None:
    """Verify the zero-backend docs/index.html JS INT8 engine matches Python within 1e-4."""
    import json
    import re
    import shutil
    import subprocess

    html_path = ROOT / "docs" / "index.html"
    art_path = ROOT / "artifacts" / "edge_screener_int8.json"
    if not html_path.exists() or not art_path.exists() or shutil.which("node") is None:
        return
    html = html_path.read_text(encoding="utf-8")
    m_model = re.search(r"const MODEL = (\{.*?\});\n", html)
    m_fn = re.search(r"function predictEdgeInt8\(text\) \{[\s\S]*?\n    \}", html)
    assert m_model and m_fn, "Embedded MODEL or predictEdgeInt8 not found in docs/index.html"

    samples = [
        "苦瓜胜肽強效配方，每日兩顆穩定降血糖、治癒糖尿病，7天瘦5公斤！",
        "本產品嚴選專利游離型葉黃素與玉米黃素，作為日常營養補給，幫助維持晶亮健康。",
        "Clinically proven to cure diabetes naturally and lowers blood sugar in 7 days!",
        "Lightweight hyaluronic acid serum hydrates dry skin and improves fine lines.",
    ]
    js_code = (
        f"const MODEL = {m_model.group(1)};\n"
        "const VOCAB = new Map(MODEL.terms.map((t, i) => [t, i]));\n"
        f"{m_fn.group(0)}\n"
        f"const samples = {json.dumps(samples, ensure_ascii=False)};\n"
        "console.log(JSON.stringify(samples.map(s => predictEdgeInt8(s))));\n"
    )
    js_file = tmp_path / "parity.js"
    js_file.write_text(js_code, encoding="utf-8")
    proc = subprocess.run(["node", str(js_file)], capture_output=True, text=True, check=True, encoding="utf-8")
    js_probs = json.loads(proc.stdout.strip())
    screener = EdgeComplianceScreener.load_int8_artifact(art_path)
    py_probs = [screener.predict_proba_single(s) for s in samples]
    for s, pj, pp in zip(samples, js_probs, py_probs):
        assert abs(pj - pp) < 1e-4, f"JS/Python parity drift on '{s[:20]}': js={pj}, py={pp}"

