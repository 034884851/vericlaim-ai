# VeriClaim AI（標檢智盾）

**Edge-Cloud Lightweight Multi-Agent Regulatory & Claim Compliance Engine** for Taiwan (**TFDA / BSMI / NCC**) and US (**FDA 21 CFR 101.93 / FTC §5**) product labels and marketing copy.

- **Live Zero-Backend In-Browser INT8 Demo**: https://034884851.github.io/vericlaim-ai/
- **License**: Apache License 2.0 ([LICENSE](LICENSE))
- **100% Non-Chinese Open-Source & US/EU Cloud Stack**: Python, FastAPI, NumPy, scikit-learn, httpx, **NVIDIA Nemotron 3.5 Super VL** (via Nebius Token Factory), **Tavily** Search API, **Composio** / GitHub Issues.

![Architecture](docs/figures/fig1_architecture_4agent.png)

## Why Edge-Cloud Cascaded Compliance?

Sending every product listing directly to a large multimodal cloud model is expensive and risks leaking unreleased product formulations; relying on pure regex rules misses **22.5%** of paraphrased violations. **VeriClaim AI** deploys a **38.0 KB INT8 quantized classifier + deterministic statutory guard (`0.105 ms` CPU, 0 GPU)** directly on the edge/browser to fast-pass safe listings with **0 cloud tokens**, escalating only high-risk claims or product packaging images to the cloud 4-Agent verification loop.

## Verified Ablation Benchmark (400 Bilingual Samples · Strict 80/20 Hold-out)

![Ablation Benchmark](docs/figures/fig2_edge_int8_ablation_v2.png)

| Configuration | Hold-out AUC (`n=80`) | Hold-out F1 | Recall | CPU Latency | Cloud Bypass | Missed Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regex-Only Baseline | 0.8875 | 0.8732 | 77.5% | 0.022 ms | — | 22.5% |
| FP32 Edge Model (`105.4 KB`) | 0.9950 | 0.9500 | 95.0% | — | — | — |
| **INT8 Edge Model (`38.0 KB`, `2.77×` smaller)** | 0.9950 | 0.9500 | 95.0% | 0.083 ms | 50.0% | 5.0% |
| **Hybrid Edge Gate (INT8 + Statutory Guard)** | **0.9994** | **0.9756** | **100.0%** | **0.105 ms** | **47.5%** | **0.0%** |

*(5-Fold Stratified CV on the 320-sample train split confirms consistent performance: Hybrid Edge Gate achieves `0.9986` AUC, `0.9811` F1, `49.38%` cloud bypass, and `1.87%` missed violation rate. See [`deliverables/benchmark_metrics.json`](deliverables/benchmark_metrics.json).)*

## 4-Agent Verification Architecture

1. **Agent 1 (`EdgeCascadeRouterAgent`)** — Sub-millisecond 38 KB INT8 + statutory guard (`src/vericlaim/edge_screener.py`, also compiled into pure JS in `docs/index.html` with `< 1e-4` numerical parity).
2. **Agent 2 (`VisionClaimExtractorAgent`)** — Parses product packaging images via **Nebius Token Factory (`nvidia/Nemotron-3.5-Super-VL`)** OpenAI-compatible Vision API.
3. **Agent 3 (`RegulatoryFactCheckAgent`)** — Queries **Tavily Search API** + verifies Taiwan (`食安法第28條`, `化粧品法第10條`, `健康食品法第14條`, `商品檢驗法 BSMI`) & US (`FDA 21 CFR 101.93`, `FTC §5`) rules with official URL citations.
4. **Agent 4 (`RedlineAndActionAgent`)** — Flags exact redlined spans, drafts legally compliant marketing rewrites, and prepares **Composio / GitHub Issues** review tickets.

## Quick Start & Verification

```bash
pip install -r requirements.txt
python scripts/run_v2_benchmark.py
pytest tests/test_vericlaim.py -v
uvicorn vericlaim.app:app --app-dir src --port 8080
```

Optional live cloud agent keys (set via environment variables; never commit secrets):

```bash
export NEBIUS_API_KEY="your-nebius-token-factory-key"
export TAVILY_API_KEY="your-tavily-api-key"
```
