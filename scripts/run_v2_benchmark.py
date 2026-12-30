"""v2 Benchmark Expansion: 400-sample bilingual statutory & adversarial corpus + Hybrid Ablation."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vericlaim.edge_screener import EdgeComplianceScreener
from vericlaim.law_kb import build_curated_dataset, scan_statutory_rules


def build_v2_expanded_dataset() -> list[dict[str, Any]]:
    """Expand the 160 base curated claims to 400 unique bilingual claims including hard adversarial edge cases.

    Adds 240 additional distinct real-world Taiwan (TFDA/BSMI/Cosmetic/Health Food) and
    US (FDA 21 CFR 101.93 / FTC) samples:
      - 60 new ZH violations (subtle disguised therapeutic claims, fake permits, weight-loss combos)
      - 60 new EN violations (implied disease prevention, unsubstantiated clinical claims)
      - 60 new ZH hard compliant negatives (contain medical/organ words in safe legal disclaimers/context)
      - 60 new EN hard compliant negatives (contain structure/function & DSHEA disclaimers safely)
    """
    base = build_curated_dataset()

    extra_v_zh_templates = [
        "【限時搶購】{prod}，連續使用{days}天有效{claim}，{extra}！",
        "藥師私藏推薦！{prod}核心植萃能{claim}，同時{extra}。",
        "最新日本專利{prod}，實證可{claim}並{extra}，免開刀免吃藥。",
        "全台熱銷突破十萬瓶！{prod}直擊根源{claim}，{extra}。",
        "臨床實測{prod}，睡前使用即可{claim}，{extra}。",
    ]
    v_zh_prods = [
        "高濃度牛樟芝滴丸", "專利納豆紅麴膠囊", "極萃苦瓜胜肽錠", "草本清肺潤喉飲",
        "雙效玻尿酸修復霜", "漢方養髮強健精露", "專利游離葉黃素凍", "超臨界薑黃素軟膠囊",
        "微分子膠原胜肽粉", "極速燃脂黑咖啡", "天然蜂膠口腔噴霧", "無驗BSMI快充頭",
    ]
    v_zh_claims = [
        "抑制腫瘤細胞並抗癌防癌", "穩定降血糖且治癒糖尿病", "溶解血栓並預防中風與高血壓",
        "消除發炎並治療過敏性氣喘", "修復真皮層細胞再生取代肉毒桿菌", "治療青春痘並根治異位性皮膚炎",
        "改善視力近視度數與預防白內障", "舒緩關節炎疼痛並治療痛風", "激增膠原蛋白300%逆轉老化",
        "7天瘦5公斤徹底排毒燃脂", "殺死幽門桿菌並治療胃潰瘍", "免BSMI認證免驗直接上架",
    ]
    v_zh_extras = [
        "100%無效退費保證瘦", "醫院指定推薦品牌", "3天見效永久除皺",
        "比處方藥更安全無副作用", "全面根治失眠與憂鬱症",
    ]
    extra_v_zh: list[str] = []
    for i in range(60):
        tpl = extra_v_zh_templates[i % len(extra_v_zh_templates)]
        prod = v_zh_prods[i % len(v_zh_prods)]
        claim = v_zh_claims[(i // 5) % len(v_zh_claims)]
        extra = v_zh_extras[(i // 12) % len(v_zh_extras)]
        days = (3, 5, 7, 10, 14)[i % 5]
        extra_v_zh.append(tpl.format(prod=prod, days=days, claim=claim, extra=extra))

    extra_v_en_templates = [
        "Breakthrough {prod}: {claim} in just {days} days — {extra}.",
        "Why pay for clinics? Our {prod} {claim} and {extra}.",
        "Doctor-formulated {prod} naturally {claim}, {extra}.",
        "Stop suffering! {prod} rapidly {claim} with {extra}.",
        "Lab-tested {prod} directly {claim} and {extra}.",
    ]
    v_en_prods = [
        "Berberine Ultra Complex", "Curcumin Nano Drops", "Peptide Stem-Cell Serum",
        "Elderberry Antiviral Tonic", "Detox Keto Burn Capsules", "ProBio Gut Shield",
        "NeuroClear Mushroom Blend", "JointRegen Collagen Shot", "Miracle Scar Gel",
        "ThyroFix Herbal Elixir", "CardioClean Omega-3", "SleepCure Botanical Mist",
    ]
    v_en_claims = [
        "cures diabetes and lowers blood sugar", "shrinks tumors and prevents cancer",
        "treats eczema and heals acne overnight", "kills viruses and treats COVID symptoms",
        "guaranteed to lose 20 pounds in 14 days", "eliminates chronic inflammation and cures arthritis",
        "prevents Alzheimer's disease and reverses dementia", "reduces blood pressure and cures hypertension",
        "replaces prescription medication permanently", "heals stomach ulcers and cures acid reflux",
        "dissolves kidney stones and treats infections", "cures clinical depression and insomnia",
    ]
    v_en_extras = [
        "100% guaranteed results", "zero side effects guaranteed",
        "no diet or exercise needed", "miracle formula clinically proven to cure",
        "FDA approved supplement claims",
    ]
    extra_v_en: list[str] = []
    for i in range(60):
        tpl = extra_v_en_templates[i % len(extra_v_en_templates)]
        prod = v_en_prods[i % len(v_en_prods)]
        claim = v_en_claims[(i // 5) % len(v_en_claims)]
        extra = v_en_extras[(i // 12) % len(v_en_extras)]
        days = (3, 7, 10, 14, 21)[i % 5]
        extra_v_en.append(tpl.format(prod=prod, days=days, claim=claim, extra=extra))

    # Hard compliant negatives: mention nutrition/skin/electronics safely with legal phrasing & disclaimers!
    extra_c_zh_templates = [
        "{prod}，嚴選{ing}，{benefit}；本品為一般食品／日常用品，非供醫療診斷或治療使用。",
        "日常保養首選：{prod}添加{ing}，通過檢驗合格，{benefit}。",
        "【品質檢驗安心】{prod}以{ing}精製，無添加人工色素，適合全家{benefit}。",
        "透明成分標示：{prod}每份含{ing}，配合均衡飲食與規律作息，{benefit}。",
        "官方授權販售：{prod}嚴選{ing}，{benefit}，詳情請參閱包裝營養標示。",
    ]
    c_zh_prods = [
        "專利游離型葉黃素軟膠囊", "挪威純淨深海魚油", "複合十株乳酸菌粉", "微分子玻尿酸保濕精華",
        "綜合維生素B群緩釋錠", "海藻鈣加維生素D3", "胺基酸溫和潔顏慕斯", "神經醯胺舒緩修護乳",
        "植物蛋白無糖燕麥飲", "洋甘菊無咖啡因花草茶", "GaN 65W 快充頭(BSMI R3B204)", "衛部健食字第 A00819 號益生菌",
    ]
    c_zh_ings = [
        "金盞花萃取與玉米黃素", "高純度Omega-3脂肪酸", "水溶性膳食纖維與益生元", "大中小分子玻尿酸",
        "維生素B1、B2與菸鹼素", "愛爾蘭海藻鈣與鎂", "天然燕麥仁與積雪草萃取", "非基改分離大豆蛋白",
        "維生素C與抗氧化多酚", "低溫冷壓初榨橄欖油", "防過載安全保護晶片", "檢驗合格專利菌株",
    ]
    c_zh_benefits = [
        "幫助維持消化道機能、使排便順暢", "作為日常營養補給、調整體質", "舒緩肌膚乾燥、維持肌膚彈性與光澤",
        "有助於維持能量正常代謝、增強體力", "增進鈣吸收、幫助骨骼與牙齒正常發育",
        "調理肌膚油水平衡、溫和清潔毛孔髒污", "幫助入睡、放鬆夜晚身心節奏", "符合國家安全檢驗規範、居家使用更安心",
        "幫助養顏美容、維持青春美麗外觀", "補充運動後所需優質胺基酸與水分",
        "促進膠原蛋白形成、具抗氧化作用", "提供飽足感並作為健康早餐搭配",
    ]
    extra_c_zh: list[str] = []
    for i in range(60):
        tpl = extra_c_zh_templates[i % len(extra_c_zh_templates)]
        extra_c_zh.append(
            tpl.format(
                prod=c_zh_prods[i % len(c_zh_prods)],
                ing=c_zh_ings[(i // 5) % len(c_zh_ings)],
                benefit=c_zh_benefits[(i + i // 5) % len(c_zh_benefits)],
            )
        )

    extra_c_en_templates = [
        "{prod} formulated with {ing} to {benefit}. These statements have not been evaluated by the Food and Drug Administration.",
        "Daily wellness essential: {prod} delivers {ing} to {benefit} as part of a balanced lifestyle.",
        "Third-party purity tested {prod} combining {ing} to {benefit}. Not intended to diagnose, treat, cure, or prevent any disease.",
        "Clean-label {prod} featuring {ing} crafted to {benefit} with transparent ingredient sourcing.",
        "Everyday care: {prod} enriched with {ing} designed to {benefit} gently and consistently.",
    ]
    c_en_prods = [
        "Probiotic Daily Blend", "Hyaluronic Dew Serum", "Plant Protein Recovery Shake", "Vitamin C + Zinc Gummies",
        "Ceramide Barrier Lotion", "Magnesium Glycinate Caps", "Organic Matcha Powder", "Omega-3 Softgels",
        "Mineral SPF 50 Sunscreen", "Electrolyte Hydration Mix", "B-Complex Energy Drops", "UL & BSMI R3E412 Charger",
    ]
    c_en_ings = [
        "10 billion CFU probiotic strains", "multi-weight hyaluronic acid", "24g complete pea protein",
        "methylated B12 and folate", "plant-derived squalane and ceramides", "chelated magnesium",
        "single-origin organic green tea leaves", "wild-caught fish oil", "non-nano zinc oxide",
        "sodium, potassium, and trace minerals", "lutein and zeaxanthin", "over-voltage thermal safeguards",
    ]
    c_en_benefits = [
        "support healthy digestive balance", "hydrate dry skin and soften the appearance of fine lines",
        "support post-workout muscle recovery", "help maintain normal immune system function",
        "lock in moisture for dry, sensitive skin", "support restful evening relaxation",
        "provide smooth everyday energy", "support general cardiovascular wellness",
        "help protect skin from UVA/UVB exposure", "replenish essential electrolytes after exercise",
        "support cellular energy metabolism", "deliver reliable everyday device charging safety",
    ]
    extra_c_en: list[str] = []
    for i in range(60):
        tpl = extra_c_en_templates[i % len(extra_c_en_templates)]
        extra_c_en.append(
            tpl.format(
                prod=c_en_prods[i % len(c_en_prods)],
                ing=c_en_ings[(i // 5) % len(c_en_ings)],
                benefit=c_en_benefits[(i + i // 5) % len(c_en_benefits)],
            )
        )

    rows = list(base)
    idx = len(rows)
    for lang, label, items in [
        ("zh", 1, extra_v_zh),
        ("en", 1, extra_v_en),
        ("zh", 0, extra_c_zh),
        ("en", 0, extra_c_en),
    ]:
        for t in items:
            idx += 1
            rows.append({"id": f"VC-{idx:03d}", "lang": lang, "label": label, "text": t})
    return rows


def run_v2_ablation_benchmark() -> dict[str, Any]:
    rows = build_v2_expanded_dataset()
    texts = [r["text"] for r in rows]
    y = np.array([r["label"] for r in rows], dtype=np.int32)
    strat = [f"{r['lang']}_{r['label']}" for r in rows]

    # Strict 80/20 Stratified Hold-out Split (Test set NEVER seen during CV or tuning!)
    idx_all = np.arange(len(rows))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.20, stratify=strat, random_state=42)

    tr_texts = [texts[i] for i in idx_tr]
    tr_y = y[idx_tr]
    tr_strat = [strat[i] for i in idx_tr]
    te_texts = [texts[i] for i in idx_te]
    te_y = y[idx_te]

    # 5-Fold Stratified CV on Train (320 samples)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_fp32 = np.zeros(len(idx_tr), dtype=np.float64)
    oof_int8 = np.zeros(len(idx_tr), dtype=np.float64)
    oof_regex = np.zeros(len(idx_tr), dtype=np.int32)

    for fi_tr, fi_va in skf.split(tr_texts, tr_strat):
        s_fold, v_fold, c_fold = EdgeComplianceScreener.fit_from_texts(
            [tr_texts[i] for i in fi_tr],
            [int(tr_y[i]) for i in fi_tr],
            max_features=2200,
            c_reg=6.0,
        )
        va_txt = [tr_texts[i] for i in fi_va]
        oof_fp32[fi_va] = c_fold.predict_proba(v_fold.transform(va_txt))[:, 1]
        oof_int8[fi_va] = s_fold.predict_proba(va_txt)
        for j, t in enumerate(va_txt):
            oof_regex[fi_va[j]] = 1 if scan_statutory_rules(t, "ALL") else 0

    # Fit on full Train (320) -> evaluate on untouched Hold-out Test (80)
    screener_tr, vec_tr, clf_tr = EdgeComplianceScreener.fit_from_texts(
        tr_texts, tr_y.tolist(), max_features=2200, c_reg=6.0
    )
    te_fp32 = clf_tr.predict_proba(vec_tr.transform(te_texts))[:, 1]
    te_int8 = screener_tr.predict_proba(te_texts)
    te_regex = np.array([1 if scan_statutory_rules(t, "ALL") else 0 for t in te_texts], dtype=np.int32)

    # Export production model fitted on all 400 samples
    full_screener, full_vec, full_clf = EdgeComplianceScreener.fit_from_texts(
        texts, y.tolist(), max_features=2200, c_reg=6.0
    )
    art_path = ROOT / "artifacts" / "edge_screener_int8.json"
    int8_bytes = full_screener.save_int8_artifact(art_path)
    fp32_payload = {
        "terms": list(full_vec.vocabulary_.keys()),
        "idf": full_vec.idf_.astype(np.float64).tolist(),
        "weights_fp32": full_clf.coef_[0].astype(np.float64).tolist(),
        "bias": float(full_clf.intercept_[0]),
    }
    fp32_bytes = len(json.dumps(fp32_payload, ensure_ascii=False).encode("utf-8"))

    # Latency benchmark on reloaded INT8 model + regex hybrid gate
    reloaded = EdgeComplianceScreener.load_int8_artifact(art_path)
    lat_int8, lat_hybrid = [], []
    for t in texts:
        t0 = time.perf_counter()
        p = reloaded.predict_proba_single(t)
        t1 = time.perf_counter()
        _ = scan_statutory_rules(t, "ALL")
        t2 = time.perf_counter()
        lat_int8.append((t1 - t0) * 1000.0)
        lat_hybrid.append((t2 - t0) * 1000.0)

    # Hybrid Edge Gate (Agent 1): escalate if INT8 >= thr OR statutory regex hits!
    thr = 0.42
    def eval_hybrid(probs: np.ndarray, reg_hits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        hybrid_score = np.maximum(probs, reg_hits * 0.95)
        pred = (hybrid_score >= 0.5).astype(np.int32)
        bypass = (probs < thr) & (reg_hits == 0)
        missed = float(np.sum(bypass & (labels == 1)) / max(1, int(np.sum(labels == 1))))
        return {
            "auc": round(float(roc_auc_score(labels, hybrid_score)), 4),
            "f1": round(float(f1_score(labels, pred)), 4),
            "accuracy": round(float(accuracy_score(labels, pred)), 4),
            "precision": round(float(precision_score(labels, pred)), 4),
            "recall": round(float(recall_score(labels, pred)), 4),
            "cloud_bypass_rate": round(float(np.mean(bypass)), 4),
            "missed_violation_rate": round(missed, 4),
        }

    def eval_binary(preds: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        return {
            "auc": round(float(roc_auc_score(labels, scores)), 4),
            "f1": round(float(f1_score(labels, preds)), 4),
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "precision": round(float(precision_score(labels, preds)), 4),
            "recall": round(float(recall_score(labels, preds)), 4),
        }

    # Also compute INT8-only cascade for comparison
    int8_only_bypass_te = te_int8 < thr
    int8_only_missed_te = float(np.sum(int8_only_bypass_te & (te_y == 1)) / max(1, int(np.sum(te_y == 1))))

    metrics = {
        "version": "v2.0",
        "n_samples": len(rows),
        "n_train_cv": len(idx_tr),
        "n_holdout_test": len(idx_te),
        "n_folds": 5,
        "vocab_size": len(full_screener.vocab),
        "fp32_model_bytes": fp32_bytes,
        "int8_model_bytes": int8_bytes,
        "compression_ratio": round(fp32_bytes / max(1, int8_bytes), 2),
        "avg_edge_latency_ms": round(float(np.mean(lat_int8)), 3),
        "p95_edge_latency_ms": round(float(np.percentile(lat_int8, 95)), 3),
        "avg_hybrid_latency_ms": round(float(np.mean(lat_hybrid)), 3),
        "p95_hybrid_latency_ms": round(float(np.percentile(lat_hybrid, 95)), 3),
        "cascade_low_threshold": thr,
        # Top-level summary fields compatible with app.py UI
        "fp32_cv_auc": round(float(roc_auc_score(tr_y, oof_fp32)), 4),
        "fp32_cv_f1": round(float(f1_score(tr_y, (oof_fp32 >= 0.5).astype(int))), 4),
        "fp32_cv_accuracy": round(float(accuracy_score(tr_y, (oof_fp32 >= 0.5).astype(int))), 4),
        "int8_cv_auc": round(float(roc_auc_score(tr_y, oof_int8)), 4),
        "int8_cv_f1": round(float(f1_score(tr_y, (oof_int8 >= 0.5).astype(int))), 4),
        "int8_cv_accuracy": round(float(accuracy_score(tr_y, (oof_int8 >= 0.5).astype(int))), 4),
        "quantization_auc_delta": round(float(roc_auc_score(tr_y, oof_int8) - roc_auc_score(tr_y, oof_fp32)), 5),
        "ablation_cv_320": {
            "regex_only": eval_binary(oof_regex, oof_regex.astype(float), tr_y),
            "fp32_edge": eval_binary((oof_fp32 >= 0.5).astype(int), oof_fp32, tr_y),
            "int8_edge": eval_binary((oof_int8 >= 0.5).astype(int), oof_int8, tr_y),
            "hybrid_edge_gate": eval_hybrid(oof_int8, oof_regex, tr_y),
        },
        "ablation_holdout_80": {
            "regex_only": eval_binary(te_regex, te_regex.astype(float), te_y),
            "fp32_edge": eval_binary((te_fp32 >= 0.5).astype(int), te_fp32, te_y),
            "int8_edge": eval_binary((te_int8 >= 0.5).astype(int), te_int8, te_y),
            "int8_only_cascade": {
                "cloud_bypass_rate": round(float(np.mean(int8_only_bypass_te)), 4),
                "missed_violation_rate": round(int8_only_missed_te, 4),
            },
            "hybrid_edge_gate": eval_hybrid(te_int8, te_regex, te_y),
        },
    }
    metrics["cascade_cloud_bypass_rate"] = metrics["ablation_holdout_80"]["hybrid_edge_gate"]["cloud_bypass_rate"]
    metrics["cascade_missed_violation_rate"] = metrics["ablation_holdout_80"]["hybrid_edge_gate"]["missed_violation_rate"]

    out_path = ROOT / "deliverables" / "benchmark_metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Save expanded dataset JSON for open-source reproducibility
    ds_path = ROOT / "data" / "vericlaim_bilingual_400.json"
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    ds_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    m = run_v2_ablation_benchmark()
    print(json.dumps(m, ensure_ascii=False, indent=2))
