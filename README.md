# VeriClaim AI（標檢智盾）

**Edge-Cloud Lightweight Multi-Agent Regulatory & Claim Compliance Engine (v3.0)** for Taiwan (**TFDA / BSMI / NCC**) and US (**FDA 21 CFR 101.93 / FTC §5**) product labels, packaging images, and marketing copy.

- **Live Zero-Backend In-Browser INT8 Demo**: https://034884851.github.io/vericlaim-ai/
- **License**: Apache License 2.0 ([LICENSE](LICENSE))
- **100% Non-Chinese Open-Source & US/EU Stack**: Python, FastAPI, NumPy, scikit-learn, httpx, **Tesseract OCR (`chi_tra+eng`, Apache 2.0)**, **Microsoft `Phi-4-multimodal-instruct` (MIT)**, optional OpenAI-compatible Vision API (e.g., **NVIDIA Nemotron 3.5 Super VL**), **Tavily** Search API, **Composio** / GitHub Issues. Origin guardrails are enforced via [`data/forbidden_origins.json`](data/forbidden_origins.json).

![VeriClaim AI v3 4-Agent Architecture](deliverables/figures/fig1_architecture_4agent_v3.png)

## What's New in v3.0

1. **520-Sample Bilingual & Adversarial Benchmark** ([`data/vericlaim_bilingual_520.json`](data/vericlaim_bilingual_520.json)) — Expanded from 400 to 520 unique claims (`260` ZH / `260` EN; `260` violation / `260` compliant), adding 120 adversarial homophone evasions, exaggerated marketing copy, and lawful disclaimer edge cases under a strict 80/20 stratified hold-out split (`416` train 5-Fold CV + `104` unseen hold-out).
2. **Negation-Aware Statutory Guard & Evasion Rules** (`src/vericlaim/law_kb.py`) — Windowed negation detection distinguishes lawful disclaimers (`本品非...`, `無法治癒...`, `Does not treat, cure, or prevent...`) from deceptive pivots (`非藥物卻...`).
3. **Provider-Agnostic Agent 2 & Origin Guard** (`src/vericlaim/agents.py`) — Decoupled from any single hosted API; supports local open-source non-Chinese VLM (`custom`), OpenAI-compatible endpoints, and Tesseract `chi_tra+eng` OCR, with strict blocklist validation loaded from `data/forbidden_origins.json`.
4. **End-to-End 12-Image Packaging Benchmark on Real GPU** ([`data/sample_packaging/`](data/sample_packaging/manifest.json), [`deliverables/colab_vlm_e2e_benchmark.json`](deliverables/colab_vlm_e2e_benchmark.json)) — Evaluated both Tesseract OCR and Microsoft Phi-4 Multimodal on 12 bilingual packaging images.

## Verified Ablation Benchmark (520 Bilingual Samples · Strict 80/20 Hold-out)

![v3 Edge INT8 Ablation Benchmark](deliverables/figures/fig2_edge_int8_ablation_v3.png)

| Configuration | Hold-out AUC (`n=104`) | Hold-out F1 | Recall | CPU Latency | Cloud Bypass | Missed Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regex-Only Baseline (Negation-Guarded) | 0.9519 | 0.9495 | 90.38% | — | — | — |
| FP32 Edge Model (`123.2 KB` / `126,143 B`) | 0.9948 | 0.9615 | 96.15% | — | — | — |
| **INT8 Edge Model (`45.0 KB` / `46,054 B`, `2.74×` smaller)** | 0.9948 | 0.9615 | 96.15% | 0.086 ms | 47.12% | 1.92% |
| **Hybrid Edge Gate (INT8 + Statutory Guard)** | **1.0000** | **0.9811** | **100.0%** | **0.116 ms** | **46.15%** | **0.0%** |

- **Quantization Fidelity**: 5-Fold Stratified CV (`n=416`) AUC `0.9871` (FP32) → `0.9870` (INT8), `ΔAUC = -0.00005`; Hold-out (`n=104`) `ΔAUC = 0.00000`.
- **Adversarial Evasion Hold-out (`n=12`)**: Regex recall `75.0%` → INT8 `91.67%` → **Hybrid `100.0%`** (`0.0%` missed).
- **Lawful Disclaimer Hold-out (`n=12`)**: Negation-guarded Regex FPR `0.0%`; Hybrid fast-pass bypass rate **`83.33%`**.
- Full metrics: [`deliverables/benchmark_metrics.json`](deliverables/benchmark_metrics.json).

## End-to-End 12-Image Packaging Benchmark (Non-Chinese OCR + Open VLM)

Evaluated on `Tesla T4` (`14.56 GB` VRAM, `tesseract 5.3.4`, `torch 2.14.1+cu130`, `transformers 4.48.2`) across 12 bilingual packaging images (`9` ZH / `3` EN):

![v3 VLM E2E Benchmark](deliverables/figures/fig3_vlm_e2e_benchmark_v3.png)

| Backend (License) | Exact Verdict Accuracy | Violation Recall | Compliant Specificity | Key-Phrase Recall | Avg Latency / Image | Post-OCR Cloud Bypass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tesseract-ocr/chi_tra+eng`** (Apache 2.0) | **100.0% (12/12)** | **100.0%** | **100.0%** | **91.67%** | **1.08 s** | **33.33%** (`6,600` tokens saved/batch) |
| **`microsoft/Phi-4-multimodal-instruct`** (MIT) | **91.67% (11/12)** (`EN 100%` / `ZH 88.89%`) | **100.0%** | **100.0%** | 52.78% | 20.93 s | **33.33%** (`6,600` tokens saved/batch) |

*(On `PKG-02`, Phi-4 exhibited a greedy decoding repetition loop on dense Traditional Chinese text; even then, the INT8 Edge Gate still flagged the sample for review without missing a violation. Full per-image outputs: [`deliverables/colab_vlm_e2e_benchmark.json`](deliverables/colab_vlm_e2e_benchmark.json).)*

## 4-Agent Verification Architecture

1. **Agent 1 (`EdgeCascadeRouterAgent`)** — Sub-millisecond `45.0 KB` (`46,054 B`) INT8 classifier + negation-aware statutory guard (`src/vericlaim/edge_screener.py`, compiled to pure JS in [`docs/index.html`](docs/index.html) with `< 1e-4` numerical parity).
2. **Agent 2 (`VisionClaimExtractorAgent`)** — Provider-agnostic non-Chinese packaging extraction (`src/vericlaim/agents.py`): supports `tesseract` (`chi_tra+eng`), `custom` local open-source VLM (e.g., `microsoft/Phi-4-multimodal-instruct`), and optional OpenAI-compatible vision endpoints.
3. **Agent 3 (`RegulatoryFactCheckAgent`)** — Queries **Tavily Search API** + verifies Taiwan (`食安法第28條`, `化粧品法第10條`, `健康食品法第14條`, `商品檢驗法 BSMI`) & US (`FDA 21 CFR 101.93`, `FTC §5`) rules with official URL citations.
4. **Agent 4 (`RedlineAndActionAgent`)** — Highlights exact redlined phrases, drafts compliant marketing rewrites, and prepares **Composio / GitHub Issues** review tickets.

## Quick Start & Verification

```bash
pip install -r requirements.txt
python scripts/run_v3_benchmark.py
pytest tests/test_vericlaim.py -v
uvicorn vericlaim.app:app --app-dir src --port 8080
```

To reproduce the 12-image OCR + open-source VLM benchmark on a CUDA GPU environment:

```bash
python scripts/colab_vlm_e2e_bench.py
```

Optional live cloud agent keys (environment variables only; never commit secrets):

```bash
export NEBIUS_API_KEY="your-openai-compatible-vision-key"
export TAVILY_API_KEY="your-tavily-api-key"
```
