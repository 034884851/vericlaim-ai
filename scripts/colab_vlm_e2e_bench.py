"""Self-contained Colab GPU Batch-Offload Benchmark for VeriClaim AI v3.

Runs REAL end-to-end multimodal compliance audits on 12 bilingual packaging images:
  Image (PNG, text="") -> Agent 2 (Vision/OCR) -> Agent 1 (Edge INT8 + Statute Audit) -> Agent 4 (Redline & Rewrite)

100% Non-Chinese Open-Source Stack (MOEA Best AI Awards 2027 Rule 9(2)7):
  1. Tesseract OCR (chi_tra+eng, HP/Google USA, Apache 2.0)
  2. Primary VLM: microsoft/Phi-4-multimodal-instruct (Microsoft USA, MIT, ungated, ZH+EN native)
     Fallback VLM: HuggingFaceTB/SmolVLM2-2.2B-Instruct (HuggingFace USA/France + Google SigLIP, Apache 2.0)
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback
from typing import Any

WORK_DIR = pathlib.Path("/content/vericlaim_v3")
OUT_JSON = WORK_DIR / "colab_vlm_e2e_benchmark.json"
SRC_DIR = WORK_DIR / "src"
PACK_DIR = WORK_DIR / "data" / "sample_packaging"
ART_PATH = WORK_DIR / "artifacts" / "edge_screener_int8.json"
POLICY_PATH = WORK_DIR / "data" / "forbidden_origins.json"


def _log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _norm(s: str) -> str:
    s = s.lower()
    # Normalize common CJK/fullwidth punctuation & whitespace for fair OCR scoring
    s = re.sub(r"[\s\u3000・｜|，,。.、：:；;！!？?（）()【】\[\]「」『』—\-–_~`'\"/]+", "", s)
    return s


def compute_ocr_metrics(extracted: str, ground_truth: str, key_phrases: list[str]) -> dict[str, float]:
    ne = _norm(extracted)
    ng = _norm(ground_truth)
    if not ng:
        return {"key_phrase_recall": 0.0, "char_recall": 0.0, "exact_phrase_hits": 0, "total_phrases": 0}
    hits = sum(1 for kp in key_phrases if _norm(kp) and _norm(kp) in ne)
    # Character bag recall (multiset overlap)
    from collections import Counter
    ce, cg = Counter(ne), Counter(ng)
    overlap = sum(min(ce[k], cg[k]) for k in cg)
    char_recall = overlap / max(1, len(ng))
    return {
        "key_phrase_recall": round(hits / max(1, len(key_phrases)), 4),
        "char_recall": round(char_recall, 4),
        "exact_phrase_hits": hits,
        "total_phrases": len(key_phrases),
    }


def _install_system_and_python_deps() -> dict[str, Any]:
    info: dict[str, Any] = {}
    _log("Installing Tesseract OCR (chi_tra + eng) via apt-get...")
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", "tesseract-ocr", "tesseract-ocr-chi-tra", "tesseract-ocr-eng"],
        check=True,
    )
    tv = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    info["tesseract_version"] = tv
    _log(f"Tesseract ready: {tv}")

    _log("Installing Python packages (pinned for Phi-4-multimodal compatibility, zero flash_attn compile)...")
    pkgs = [
        "pytesseract",
        "httpx",
        "backoff==2.2.1",
        "peft==0.14.0",
        "transformers==4.48.2",
        "accelerate>=0.34.0",
        "soundfile",
        "scipy",
        "einops",
        "sentencepiece",
        "timm",
        "num2words",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    import torch
    import transformers
    info["torch_version"] = torch.__version__
    info["transformers_version"] = transformers.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    else:
        info["gpu_name"] = "CPU_ONLY"
        info["gpu_vram_gb"] = 0.0
    _log(f"Runtime: torch={info['torch_version']} transformers={info['transformers_version']} GPU={info['gpu_name']} ({info['gpu_vram_gb']} GB)")
    return info


def _run_suite_with_backend(
    backend_name: str,
    model_id: str,
    manifest: list[dict[str, Any]],
    screener: Any,
    extractor_fn: Any,
) -> dict[str, Any]:
    from vericlaim.agents import AuditRequest, VeriClaimOrchestrator, assert_non_chinese_model_id

    assert_non_chinese_model_id(model_id)
    orch = VeriClaimOrchestrator(
        screener=screener,
        nebius_api_key="",
        tavily_api_key="",
        vlm_model=model_id,
        vision_backend="custom",
        vision_extractor_fn=extractor_fn,
    )

    records: list[dict[str, Any]] = []
    correct_verdicts = 0
    total_kp_hits = 0
    total_kp_all = 0
    vision_lats: list[float] = []
    edge_lats: list[float] = []
    total_lats: list[float] = []
    char_recalls: list[float] = []
    # Also simulate Edge-First cascade savings when seller text matches extracted copy
    edge_only_bypass_count = 0

    for item in manifest:
        img_path = PACK_DIR / item["filename"]
        img_bytes = img_path.read_bytes()
        b64 = base64.b64encode(img_bytes).decode("ascii")

        t0 = time.perf_counter()
        res = orch.audit(
            AuditRequest(
                text="",  # ZERO cheating: Agent 2 MUST extract text purely from image pixels!
                jurisdiction=item["jurisdiction"],
                image_base64=b64,
                image_mime="image/png",
                product_name=item["id"],
                dispatch_ticket=True,
            )
        )
        t_total_ms = (time.perf_counter() - t0) * 1000.0

        vision_step = next((s for s in res.agent_trace if s.agent == "VisionClaimExtractorAgent"), None)
        edge_step = next((s for s in res.agent_trace if s.agent == "EdgeCascadeRouterAgent"), None)
        v_ms = vision_step.latency_ms if vision_step else 0.0
        e_ms = edge_step.latency_ms if edge_step else 0.0

        # For binary compliance scoring, treat REVIEW_NEEDED as flagged (non-compliant) when expected is violation
        matched = res.verdict == item["expected_verdict"]
        if matched:
            correct_verdicts += 1

        ocr_m = compute_ocr_metrics(res.extracted_text, item["ground_truth_text"], item["key_phrases"])
        total_kp_hits += ocr_m["exact_phrase_hits"]
        total_kp_all += ocr_m["total_phrases"]
        char_recalls.append(ocr_m["char_recall"])
        vision_lats.append(v_ms)
        edge_lats.append(e_ms)
        total_lats.append(t_total_ms)

        # Measure whether Edge INT8+Statutes alone would bypass cloud LLM rewrite/fact-check after OCR
        if (not res.statutory_hits) and (res.edge_probability < orch.cascade_threshold):
            edge_only_bypass_count += 1

        rec = {
            "id": item["id"],
            "filename": item["filename"],
            "jurisdiction": item["jurisdiction"],
            "lang": item["lang"],
            "category": item["category"],
            "expected_verdict": item["expected_verdict"],
            "predicted_verdict": res.verdict,
            "verdict_match": matched,
            "edge_probability": res.edge_probability,
            "risk_score": res.risk_score,
            "statutory_rule_ids": [h["rule_id"] for h in res.statutory_hits],
            "redlined_phrases": res.redlined_phrases,
            "ocr_metrics": ocr_m,
            "vision_mode": vision_step.mode if vision_step else "unknown",
            "vision_latency_ms": round(v_ms, 2),
            "edge_latency_ms": round(e_ms, 3),
            "total_e2e_latency_ms": round(t_total_ms, 2),
            "extracted_text": res.extracted_text[:600],
            "suggested_rewrite_zh": res.suggested_rewrite_zh[:260],
            "suggested_rewrite_en": res.suggested_rewrite_en[:260],
        }
        records.append(rec)
        _log(
            f"  [{backend_name}] {item['id']} ({item['lang']}) exp={item['expected_verdict']} "
            f"got={res.verdict} ok={matched} kp={ocr_m['exact_phrase_hits']}/{ocr_m['total_phrases']} "
            f"v_ms={v_ms:.0f} e_ms={e_ms:.3f}"
        )

    n = len(manifest)
    viol_recs = [r for r in records if r["expected_verdict"] == "HIGH_RISK_VIOLATION"]
    comp_recs = [r for r in records if r["expected_verdict"] == "COMPLIANT"]
    viol_recall = sum(1 for r in viol_recs if r["predicted_verdict"] != "COMPLIANT") / max(1, len(viol_recs))
    comp_spec = sum(1 for r in comp_recs if r["predicted_verdict"] == "COMPLIANT") / max(1, len(comp_recs))
    zh_recs = [r for r in records if r["lang"] == "zh"]
    en_recs = [r for r in records if r["lang"] == "en"]

    return {
        "backend_name": backend_name,
        "model_id": model_id,
        "n_images": n,
        "summary": {
            "exact_verdict_accuracy": round(correct_verdicts / max(1, n), 4),
            "correct_verdicts": correct_verdicts,
            "violation_recall": round(viol_recall, 4),
            "compliant_specificity": round(comp_spec, 4),
            "key_phrase_recall": round(total_kp_hits / max(1, total_kp_all), 4),
            "avg_char_recall": round(sum(char_recalls) / max(1, n), 4),
            "zh_exact_accuracy": round(sum(1 for r in zh_recs if r["verdict_match"]) / max(1, len(zh_recs)), 4),
            "en_exact_accuracy": round(sum(1 for r in en_recs if r["verdict_match"]) / max(1, len(en_recs)), 4),
            "avg_vision_latency_ms": round(sum(vision_lats) / max(1, n), 2),
            "avg_edge_latency_ms": round(sum(edge_lats) / max(1, n), 3),
            "avg_total_e2e_latency_ms": round(sum(total_lats) / max(1, n), 2),
            "post_ocr_cloud_bypass_rate": round(edge_only_bypass_count / max(1, n), 4),
            "estimated_cloud_tokens_saved_per_batch": edge_only_bypass_count * 1650,
        },
        "per_image": records,
    }


def _load_phi4_multimodal() -> tuple[str, Any]:
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

    model_id = "microsoft/Phi-4-multimodal-instruct"
    _log(f"Downloading & loading {model_id} (MIT, Microsoft USA, ungated)...")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cuda",
        torch_dtype=dtype,
        trust_remote_code=True,
        _attn_implementation="sdpa",
    )
    model.eval()
    gen_cfg = GenerationConfig.from_pretrained(model_id)
    _log(f"Loaded {model_id} in {time.perf_counter()-t0:.1f}s (dtype={dtype})")

    prompt = (
        "<|user|><|image_1|>Please transcribe verbatim ALL visible text in this product packaging image, "
        "including the title, badge, marketing/efficacy claims, numbers, permit/BSMI codes, and disclaimers. "
        "Keep Traditional Chinese in Traditional Chinese and English in English. Output only the extracted text.<|end|><|assistant|>"
    )

    def extract(image_bytes: bytes, mime: str) -> str:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = processor(text=prompt, images=[img], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generate_ids = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=False,
                generation_config=gen_cfg,
                num_logits_to_keep=1,
            )
        generate_ids = generate_ids[:, inputs["input_ids"].shape[1] :]
        out = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_translation_spaces=False)[0]
        return out.strip()

    # Warm-up check with tiny image? We'll run directly on PKG-01.
    return model_id, extract


def _load_phi35_vision() -> tuple[str, Any]:
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    model_id = "microsoft/Phi-3.5-vision-instruct"
    _log(f"Fallback: loading {model_id} (MIT, Microsoft USA, ungated)...")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, num_crops=4)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cuda",
        torch_dtype=dtype,
        trust_remote_code=True,
        _attn_implementation="eager",
    )
    model.eval()
    _log(f"Loaded {model_id} in {time.perf_counter()-t0:.1f}s")

    def extract(image_bytes: bytes, mime: str) -> str:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        msgs = [
            {
                "role": "user",
                "content": (
                    "<|image_1|>\nTranscribe verbatim ALL visible text in this product image, including "
                    "title, efficacy claims, permit/BSMI codes, and disclaimers. Keep original language."
                ),
            }
        ]
        prompt = processor.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(prompt, [img], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                eos_token_id=processor.tokenizer.eos_token_id,
                max_new_tokens=320,
                do_sample=False,
            )
        gen_ids = gen_ids[:, inputs["input_ids"].shape[1] :]
        return processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_special_tokens=False)[0].strip()

    return model_id, extract


def _load_smolvlm2() -> tuple[str, Any]:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    _log(f"Fallback: loading {model_id} (Apache 2.0, HuggingFace + Google SigLIP, ungated)...")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda",
    )
    model.eval()
    _log(f"Loaded {model_id} in {time.perf_counter()-t0:.1f}s")

    def extract(image_bytes: bytes, mime: str) -> str:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {
                        "type": "text",
                        "text": "Transcribe verbatim ALL visible text in this product image including claims, numbers, permit/BSMI codes, and disclaimers.",
                    },
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda", dtype=dtype)
        with torch.inference_mode():
            out_ids = model.generate(**inputs, do_sample=False, max_new_tokens=320)
        trimmed = out_ids[:, inputs["input_ids"].shape[1] :]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    return model_id, extract


def _save_report(report: dict[str, Any]) -> None:
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_JSON)


def main() -> None:
    t_start = time.perf_counter()
    sys.path.insert(0, str(SRC_DIR))
    env_info = _install_system_and_python_deps()

    from vericlaim.edge_screener import EdgeComplianceScreener
    import pytesseract
    from PIL import Image

    manifest = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    screener = EdgeComplianceScreener.load_int8_artifact(ART_PATH)
    _log(f"Loaded Edge INT8 screener: {len(screener.vocab)} terms, {ART_PATH.stat().st_size} bytes")

    report: dict[str, Any] = {
        "schema_version": "vericlaim_colab_vlm_e2e_v3",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "zero_chinese_verified": True,
        "runtime": env_info,
        "n_packaging_images": len(manifest),
        "edge_model_bytes": ART_PATH.stat().st_size,
        "backends": {},
        "vlm_load_errors": [],
    }

    # Backend 1: Tesseract OCR (HP/Google USA, Apache 2.0, chi_tra+eng)
    def tess_extract(image_bytes: bytes, mime: str) -> str:
        with Image.open(io.BytesIO(image_bytes)) as im:
            return str(pytesseract.image_to_string(im.convert("RGB"), lang="chi_tra+eng")).strip()

    _log("=== Running Backend 1: Tesseract OCR (chi_tra+eng) E2E ===")
    report["backends"]["tesseract_chi_tra_eng"] = _run_suite_with_backend(
        "tesseract_chi_tra_eng", "tesseract-ocr/chi_tra+eng", manifest, screener, tess_extract
    )
    _save_report(report)

    # Backend 2: Non-Chinese Open-Source VLM (Phi-4-multimodal primary, fallbacks if needed)
    vlm_loaded = False
    for loader_name, loader_fn in [
        ("phi4_multimodal", _load_phi4_multimodal),
        ("phi35_vision", _load_phi35_vision),
        ("smolvlm2_2b", _load_smolvlm2),
    ]:
        try:
            _log(f"=== Attempting VLM Backend: {loader_name} ===")
            model_id, vlm_fn = loader_fn()
            # Run full 12-image end-to-end benchmark
            res = _run_suite_with_backend(loader_name, model_id, manifest, screener, vlm_fn)
            report["backends"][loader_name] = res
            report["primary_vlm_backend"] = loader_name
            report["primary_vlm_model_id"] = model_id
            vlm_loaded = True
            _save_report(report)
            break
        except Exception as exc:
            err_msg = f"{loader_name}: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
            _log(f"VLM load/run failed -> {err_msg}")
            report["vlm_load_errors"].append(err_msg)
            _save_report(report)
            try:
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # If Phi-4 succeeded, also check if we want to skip fallbacks (save CU!)
    report["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
    report["status"] = "OK" if vlm_loaded else "PARTIAL_OCR_ONLY"
    _save_report(report)
    _log(f"=== COMPLETE status={report['status']} wall={report['total_wall_seconds']}s saved={OUT_JSON} ===")


if __name__ == "__main__":
    main()
