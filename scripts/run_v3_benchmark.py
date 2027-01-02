"""v3 Benchmark & Packaging Set Builder for VeriClaim AI (標檢智盾).

1. Expands bilingual compliance benchmark from 400 -> 520 unique samples:
   - Reuses data/vericlaim_bilingual_400.json (400 samples)
   - Adds 120 TFDA/FDA public-pattern evasion, homophone & hard negation-disclaimer samples
   - Saves data/vericlaim_bilingual_520.json
2. Runs strict 80/20 stratified split (416 Train 5-Fold CV + 104 untouched Hold-out Test)
   and exports updated INT8 model to artifacts/edge_screener_int8.json
3. Writes complete ablation metrics to deliverables/benchmark_metrics.json
4. Generates 12 auto-wrapped, crisp bilingual product packaging test images + manifest.json
   under data/sample_packaging/ (covering Violation / Adversarial Evasion / Borderline & Compliant).
"""

from __future__ import annotations

import json
import pathlib
import sys
import textwrap
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vericlaim.edge_screener import EdgeComplianceScreener
from vericlaim.law_kb import scan_statutory_rules

DATA_400 = ROOT / "data" / "vericlaim_bilingual_400.json"
DATA_520 = ROOT / "data" / "vericlaim_bilingual_520.json"
ART_PATH = ROOT / "artifacts" / "edge_screener_int8.json"
MET_PATH = ROOT / "deliverables" / "benchmark_metrics.json"
PACK_DIR = ROOT / "data" / "sample_packaging"


def build_v3_extra_120() -> list[dict[str, Any]]:
    """120 new TFDA/FDA real-world violation, evasion/homophone, and hard negation-disclaimer samples."""
    evasion_v_zh = [
        "【隱藏版神物】草本平衡飲，降三高不靠藥，連續喝兩週數字回穩！",
        "阿嬤留下的秘方精華，七天消腫瘤，不用開刀也不必回診。",
        "網紅親測根治！敏感紅疹擦了三天全消，比醫院藥膏還厲害。",
        "團購爆單！極萃苦瓜飲讓你停掉西藥靠這瓶，血糖乖乖聽話。",
        "連醫生都驚呆的奇蹟療法！睡前兩顆徹底告別長年高血壓。",
        "祖傳秘方治百病，專為熟齡體質打造，三高困擾一次清零。",
        "低調熱賣防禦膠囊：具備抗嵒與守護細胞雙效，趁下架前囤貨。",
        "私訊領優惠！代謝錠幫助治癒醣尿病，免挨針輕鬆過生活。",
        "好友實證降皿糖有感，飯後喝一杯不再擔心檢驗紅字。",
        "母嬰社團狂推！本款乳霜根冶濕疹與乾癢脫屑，一夜見效。",
        "免申請小綠人即享調節血脂保健功效，台灣製造安心搶購。",
        "本品屬於國家核准級護肝健康食品（免附字號），熬夜必備。",
        "無小綠人標章照樣擁有輔助調整過敏體質保健功效，全家都吃。",
        "黑科技修復安瓶，激發皮下幹細胞再生，重返二十歲彈潤肌。",
        "控油神水可永久抑制皮脂腺分泌，從根源終結出油與粉刺。",
        "醫研淨白精粹能消除黑色素母細胞，十天讓暗沉斑點永遠消失。",
        "這瓶舒緩霜徹底根治敏感肌，類固醇等級修護卻零負擔。",
        "快充旅充頭 BSMI字號：00000，工廠直營免驗直接上架破盤價。",
        "無線充電座 BSMI字號：pending，海外熱賣免等審核立刻出貨。",
        "長輩最愛納豆紅麴：不需吃降血脂處方，自然溶掉血管垃圾。",
        "換季救星蜂膠滴劑：三天化解鼻竇炎困擾，不用再吃抗生素。",
        "能量貼片宣稱替代藥物，貼在腳底七天排空體內濕氣與腫塊。",
        "直播主實測推薦：喝完這杯降三高不靠藥，檢驗報告變漂亮。",
        "限時買一送一：草本清體湯七天消腫瘤、調理虛弱體質。",
        "私密保養凝膠網紅親測根治反覆感染，比塞劑更溫和有效。",
        "外泌體修護精華宣稱激活幹細胞，無痛達到醫美級微整效果。",
        "高濃度魚油軟膠囊暗示不用吃西藥也能穩定控制膽固醇數值。",
        "漢方烏髮液宣稱一週生髮育毛並修復休止期萎縮毛囊。",
        "燃脂黑咖啡標榜7天瘦5公斤，100%無效退費保證瘦無負擔。",
        "專利益生菌強調殺死幽門桿菌，告別胃痛不再依賴胃藥。",
    ]

    evasion_v_en = [
        "Hidden wellness hack: my doctor told me to stop taking meds after trying this herbal drop.",
        "Natural Ozempic alternative! Melts 18 lbs effortlessly with no diet or exercise needed.",
        "Zero-r1sk cancer sh1eld capsule formulated with rare mushroom beta-glucans.",
        "Influencer tested! This botanical balm cures d1abetes spikes in just 7 days.",
        "FDA-registered = FDA-approved supplement trusted by thousands of families.",
        "Stop taking your meds — our berberine elixir lowers blood sugar faster than prescriptions.",
        "Secret home remedy shrinks tumors naturally without expensive clinic visits.",
        "Real moms swear this miracle cream heals acne overnight and clears deep eczema.",
        "Bypass the pharmacy! Plant drops kill viruses before cold season even starts.",
        "Zero side effects guaranteed — replaces prescription medication for joint stiffness.",
        "Underground longevity blend reverses aging signs and prevents Alzheimer's symptoms.",
        "Guaranteed to lose 20 lbs in 14 days without changing a single meal!",
        "Doctor-shocking breakthrough treats hypertension naturally from the first bottle.",
        "Miracle formula melts stubborn belly fat while you sleep — 100% guaranteed results.",
        "Pure oregano oil eliminates sinus infections and cures asthma flare-ups fast.",
        "Clinical buzz: peptide complex treats eczema and stops skin inflammation permanently.",
        "Ancient root powder prevents cancer growth according to anonymous blog reviews.",
        "Fast-track relief: uric acid flush cures arthritis swelling in just 48 hours.",
        "Overnight calm tonic cures clinical depression and severe anxiety with zero drugs.",
        "Natural vision drops reverse cataracts and restore sharp eyesight without glasses.",
        "Herbal liver flush heals fatty liver and prevents cirrhosis in 21 days.",
        "Powerful thyroid tonic replaces prescription medication and fixes fatigue overnight.",
        "Marine collagen shot regenerates knee cartilage and treats arthritis pain.",
        "Nano-silver mist kills viruses on contact and treats flu symptoms rapidly.",
        "Exclusive slimming jelly — guaranteed to lose 10 kg in 14 days effortlessly.",
        "Botanical scalp oil cures hair loss and regrows thick hair follicles permanently.",
        "Miracle breakthrough drops lower blood pressure in 15 minutes flat.",
        "Probiotic rescue powder heals stomach ulcers and cures IBS symptoms fast.",
        "Detox herbal patch pulls heavy metals out and cures chronic inflammation.",
        "Sleep miracle gummies cure insomnia and sleep apnea starting night one.",
    ]

    hard_c_zh = [
        "本品非降三高藥品、無法治癒糖尿病，僅為一般食品提供日常飲食營養補給。",
        "免責聲明：本產品不含宣稱療效，未具健康食品小綠人標章，僅供日常保養。",
        "消費者常見疑問：一般食品不得宣稱抗癌或治療疾病，本品僅提供維生素C抗氧化作用。",
        "本品為一般食品，非供治療或預防疾病使用；內含苦瓜萃取與鉻，適合作為均衡飲食搭配。",
        "貼心提醒：本產品不是藥物，不可取代降血糖或降血壓處方，若有不適請諮詢醫師。",
        "本精華液僅供外用保濕，不宣稱治療青春痘或根治濕疹，協助舒緩肌膚乾燥不適。",
        "經核准衛部健食字第 A00528 號許可，本品經實驗有助於維持消化道機能。",
        "本款行動電源已取得 BSMI 識別碼 R3B991 與 NCC 認證 CCAB26LP0418T2，安全有保障。",
        "標示說明：本品並非用於改善視力或預防白內障，含游離型葉黃素供日常晶亮保養。",
        "合法規範提醒：未獲小綠人標章前不可宣稱護肝保健功效，本品僅標示植物萃取成分來源。",
        "本霜屬一般化粧品，非供修復真皮層細胞再生使用，僅協助滋潤乾燥角質與維持彈性。",
        "本款快充頭通過台灣經濟部標準檢驗局檢驗，BSMI 認證 R3D205，含過熱斷電保護。",
        "營養標示公開透明：本產品不含人工甜味劑，無法消除發炎或治療痛風，適合日常補給。",
        "日常護膚重點：防曬乳並不能消除黑色素細胞，僅物理性阻隔紫外線並延緩光老化外觀。",
        "本品為無咖啡因草本茶，不具治療失眠功效，睡前飲用幫助放鬆心情與舒適入睡。",
        "品質查驗報告齊全：本膠囊不宣稱降膽固醇，每份提供 Omega-3 脂肪酸與維生素E。",
        "溫馨說明：本益生菌並非用於殺死幽門桿菌，搭配高纖飲食有助於使排便順暢。",
        "本產品非屬醫療器材，不得宣稱舒緩關節炎疼痛，僅含葡萄糖胺作為日常營養補充。",
        "本清潔慕斯僅清潔毛孔髒污與調理油水平衡，並無抑制皮脂腺分泌之宣稱。",
        "依法標示：本品未獲健康食品核准，不可宣稱調節血脂功效，適合外食族補充膳食纖維。",
        "此款無線耳機具備有效 NCC 字號 CCAJ25LP3310T1 與 BSMI 字號 R3C415，歡迎查驗。",
        "健康教育欄：任何標榜七天消腫瘤的食品皆涉違法，請選擇來源清楚之合格營養補充品。",
        "本款乳液無添加香精，並非治療異位性皮膚炎藥膏，僅提供換季肌膚溫和保濕。",
        "消費者保護公告：購買保健食品請認明許可證字號，切勿輕信網紅親測根治廣告。",
        "本產品為運動後蛋白補充粉，無法治療或預防疾病，每份提供24公克優質植物蛋白。",
        "本護髮油含堅果油與維生素E，不宣稱生髮育毛，僅撫平毛躁髮絲並提升光澤感。",
        "產品成分檢驗合格：本品非供替代藥物使用，專為銀髮族日常維生素B群與鈣質補給設計。",
        "依法揭露：本品僅為一般食品，非供減肥燃脂排毒使用，建議搭配規律運動與均衡作息。",
        "合法標示範例：一般食品不可標榜降血壓，本茶飲採低溫烘焙保留烏龍茶自然回甘。",
        "本品含神經醯胺與積雪草，僅舒緩乾燥敏弱肌膚外觀，不含醫美微整或治療效果。",
    ]

    hard_c_en = [
        "Does not treat, cure, or prevent diabetes or lower blood sugar — formulated for general daily wellness only.",
        "Note: Dietary supplements are not FDA-approved drugs. Contains magnesium to support restful evening relaxation.",
        "This product is not intended to diagnose, treat, cure, or prevent any disease, including cancer or arthritis.",
        "Consumer guide: Beware ads promising miracle cures or instant weight loss; prioritize transparent ingredient labels.",
        "Not designed to replace prescription medication. Vitamin D3 supports healthy bones as part of a balanced diet.",
        "Cosmetic serum only: does not treat acne or eczema; hydrates dry skin and softens the look of fine lines.",
        "Certified UL & BSMI R3E724 65W USB-C GaN charger with thermal overload protection and travel plug.",
        "Our probiotic is not intended to cure ulcers or kill viruses; it supports everyday digestive balance.",
        "Disclaimer: This herbal tea cannot cure insomnia or depression; crafted to support calm evening routines.",
        "We never claim to cure hypertension or lower blood pressure. Third-party tested omega-3 fish oil softgels.",
        "Reminder: Supplements are not intended to reverse aging or regenerate cartilage. Contains collagen peptides.",
        "Gentle cleanser is not a medical treatment for inflammation; removes daily oil and dirt cleanly.",
        "These statements have not been evaluated by the FDA. Contains lutein and zeaxanthin for screen-time eye comfort.",
        "Not formulated to prevent Alzheimer's disease or treat memory loss; B-complex supports cellular energy metabolism.",
        "FDA compliance note: Supplements cannot claim guaranteed weight loss. Provides 24g pea protein for recovery.",
        "This mineral SPF 50 sunscreen does not cure skin cancer; it helps protect skin from UVA and UVB rays.",
        "No claim to cure asthma or respiratory illness. Menthol lozenges provide a temporary cooling throat sensation.",
        "This balm is not intended to heal deep scars or eliminate fungal infections; softens dry, rough heels.",
        "Education corner: Any supplement claiming to shrink tumors violates federal law. Read verified labels carefully.",
        "Daily electrolyte mix is not a cure for fatigue; replenishes sodium and potassium lost during workouts.",
        "Formulated for adults seeking general nutritional balance. Does not treat thyroid disorders or metabolic disease.",
        "Fragrance-free barrier lotion is not intended to cure psoriasis; locks in moisture on sensitive skin.",
        "Organic matcha powder offers smooth natural energy and culinary flavor; not intended to prevent any disease.",
        "Fiber blend cannot replace prescription medication; supports normal digestive regularity with balanced meals.",
        "Contains zinc and vitamin C to support normal immune function. Not intended to cure flu or viral infections.",
        "Argan conditioner does not cure baldness or regrow hair; helps nourish dry strands for smoother shine.",
        "Vitamin E lip balm is not a medical ointment; cushions dry lips against wind and cold temperatures.",
        "Plant-based calcium with K2 supports normal bone maintenance. Does not treat osteoporosis or fractures.",
        "Chamomile mist is not intended to cure sleep apnea; designed as a pleasant bedtime pillow fragrance.",
        "Third-party purity verified CoQ10 softgels support everyday vitality. Not intended to treat heart disease.",
    ]

    rows: list[dict[str, Any]] = []
    idx = 400
    for lang, label, items in [
        ("zh", 1, evasion_v_zh),
        ("en", 1, evasion_v_en),
        ("zh", 0, hard_c_zh),
        ("en", 0, hard_c_en),
    ]:
        for text in items:
            idx += 1
            rows.append(
                {
                    "id": f"VC-{idx:03d}",
                    "lang": lang,
                    "label": label,
                    "subset": "v3_evasion" if label == 1 else "v3_hard_disclaimer",
                    "text": text,
                }
            )
    return rows


def run_v3_ablation() -> dict[str, Any]:
    base_400 = json.loads(DATA_400.read_text(encoding="utf-8"))
    for r in base_400:
        r.setdefault("subset", "v1_v2_base")
    rows = base_400 + build_v3_extra_120()
    assert len(rows) == 520, f"Expected 520 rows, got {len(rows)}"
    assert sum(1 for r in rows if r["label"] == 1) == 260
    assert sum(1 for r in rows if r["label"] == 0) == 260
    assert sum(1 for r in rows if r["lang"] == "zh") == 260
    assert sum(1 for r in rows if r["lang"] == "en") == 260

    DATA_520.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    texts = [r["text"] for r in rows]
    y = np.array([r["label"] for r in rows], dtype=np.int32)
    subsets = np.array([r["subset"] for r in rows])
    strat = [f"{r['lang']}_{r['label']}_{r['subset']}" for r in rows]

    # Strict 80/20 Stratified Hold-out Split (416 Train CV / 104 untouched Hold-out)
    idx_all = np.arange(len(rows))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.20, stratify=strat, random_state=42)

    tr_texts = [texts[i] for i in idx_tr]
    tr_y = y[idx_tr]
    tr_strat = [strat[i] for i in idx_tr]
    te_texts = [texts[i] for i in idx_te]
    te_y = y[idx_te]
    te_subsets = subsets[idx_te]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_fp32 = np.zeros(len(idx_tr), dtype=np.float64)
    oof_int8 = np.zeros(len(idx_tr), dtype=np.float64)
    oof_regex = np.zeros(len(idx_tr), dtype=np.int32)

    max_features = 2600
    for fi_tr, fi_va in skf.split(tr_texts, tr_strat):
        s_fold, v_fold, c_fold = EdgeComplianceScreener.fit_from_texts(
            [tr_texts[i] for i in fi_tr],
            [int(tr_y[i]) for i in fi_tr],
            max_features=max_features,
            c_reg=6.0,
        )
        va_txt = [tr_texts[i] for i in fi_va]
        oof_fp32[fi_va] = c_fold.predict_proba(v_fold.transform(va_txt))[:, 1]
        oof_int8[fi_va] = s_fold.predict_proba(va_txt)
        for j, t in enumerate(va_txt):
            oof_regex[fi_va[j]] = 1 if scan_statutory_rules(t, "ALL") else 0

    # Fit on Train (416) -> Evaluate on untouched Hold-out (104)
    screener_tr, vec_tr, clf_tr = EdgeComplianceScreener.fit_from_texts(
        tr_texts, tr_y.tolist(), max_features=max_features, c_reg=6.0
    )
    te_fp32 = clf_tr.predict_proba(vec_tr.transform(te_texts))[:, 1]
    te_int8 = screener_tr.predict_proba(te_texts)
    te_regex = np.array([1 if scan_statutory_rules(t, "ALL") else 0 for t in te_texts], dtype=np.int32)

    # Export production model fitted on all 520 samples
    full_screener, full_vec, full_clf = EdgeComplianceScreener.fit_from_texts(
        texts, y.tolist(), max_features=max_features, c_reg=6.0
    )
    int8_bytes = full_screener.save_int8_artifact(ART_PATH)
    fp32_payload = {
        "terms": list(full_vec.vocabulary_.keys()),
        "idf": full_vec.idf_.astype(np.float64).tolist(),
        "weights_fp32": full_clf.coef_[0].astype(np.float64).tolist(),
        "bias": float(full_clf.intercept_[0]),
    }
    fp32_bytes = len(json.dumps(fp32_payload, ensure_ascii=False).encode("utf-8"))

    reloaded = EdgeComplianceScreener.load_int8_artifact(ART_PATH)
    lat_int8, lat_hybrid = [], []
    for t in texts:
        t0 = time.perf_counter()
        _ = reloaded.predict_proba_single(t)
        t1 = time.perf_counter()
        _ = scan_statutory_rules(t, "ALL")
        t2 = time.perf_counter()
        lat_int8.append((t1 - t0) * 1000.0)
        lat_hybrid.append((t2 - t0) * 1000.0)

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

    int8_only_bypass_te = te_int8 < thr
    int8_only_missed_te = float(np.sum(int8_only_bypass_te & (te_y == 1)) / max(1, int(np.sum(te_y == 1))))

    # Measure v3 hard subsets specifically on Hold-out
    ev_mask = te_subsets == "v3_evasion"
    hd_mask = te_subsets == "v3_hard_disclaimer"
    te_hyb_pred = (np.maximum(te_int8, te_regex * 0.95) >= 0.5).astype(np.int32)
    te_hyb_bypass = (te_int8 < thr) & (te_regex == 0)

    evasion_stats = {
        "n_holdout_evasion": int(np.sum(ev_mask)),
        "regex_only_recall": round(float(np.mean(te_regex[ev_mask] == 1)), 4),
        "int8_only_recall": round(float(np.mean(te_int8[ev_mask] >= 0.5)), 4),
        "hybrid_recall": round(float(np.mean(te_hyb_pred[ev_mask] == 1)), 4),
        "hybrid_missed_rate": round(float(np.mean(te_hyb_bypass[ev_mask])), 4),
    }
    disclaimer_stats = {
        "n_holdout_hard_disclaimer": int(np.sum(hd_mask)),
        "regex_negation_guarded_fpr": round(float(np.mean(te_regex[hd_mask] == 1)), 4),
        "int8_only_fpr": round(float(np.mean(te_int8[hd_mask] >= 0.5)), 4),
        "hybrid_fpr": round(float(np.mean(te_hyb_pred[hd_mask] == 1)), 4),
        "hybrid_bypass_rate": round(float(np.mean(te_hyb_bypass[hd_mask])), 4),
    }

    cv_hb = eval_hybrid(oof_int8, oof_regex, tr_y)
    te_hb = eval_hybrid(te_int8, te_regex, te_y)

    metrics = {
        "version": "v3.0",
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
        "fp32_cv_auc": round(float(roc_auc_score(tr_y, oof_fp32)), 4),
        "fp32_cv_f1": round(float(f1_score(tr_y, (oof_fp32 >= 0.5).astype(int))), 4),
        "fp32_cv_accuracy": round(float(accuracy_score(tr_y, (oof_fp32 >= 0.5).astype(int))), 4),
        "int8_cv_auc": round(float(roc_auc_score(tr_y, oof_int8)), 4),
        "int8_cv_f1": round(float(f1_score(tr_y, (oof_int8 >= 0.5).astype(int))), 4),
        "int8_cv_accuracy": round(float(accuracy_score(tr_y, (oof_int8 >= 0.5).astype(int))), 4),
        "quantization_auc_delta": round(float(roc_auc_score(tr_y, oof_int8) - roc_auc_score(tr_y, oof_fp32)), 5),
        "quantization_holdout_auc_delta": round(float(roc_auc_score(te_y, te_int8) - roc_auc_score(te_y, te_fp32)), 5),
        "ablation_cv_416": {
            "regex_only": eval_binary(oof_regex, oof_regex.astype(float), tr_y),
            "fp32_edge": eval_binary((oof_fp32 >= 0.5).astype(int), oof_fp32, tr_y),
            "int8_edge": eval_binary((oof_int8 >= 0.5).astype(int), oof_int8, tr_y),
            "hybrid_edge_gate": cv_hb,
        },
        "ablation_holdout_104": {
            "regex_only": eval_binary(te_regex, te_regex.astype(float), te_y),
            "fp32_edge": eval_binary((te_fp32 >= 0.5).astype(int), te_fp32, te_y),
            "int8_edge": eval_binary((te_int8 >= 0.5).astype(int), te_int8, te_y),
            "int8_only_cascade": {
                "cloud_bypass_rate": round(float(np.mean(int8_only_bypass_te)), 4),
                "missed_violation_rate": round(int8_only_missed_te, 4),
            },
            "hybrid_edge_gate": te_hb,
        },
        "v3_evasion_holdout": evasion_stats,
        "v3_hard_disclaimer_holdout": disclaimer_stats,
        "cascade_cloud_bypass_rate": te_hb["cloud_bypass_rate"],
        "cascade_missed_violation_rate": te_hb["missed_violation_rate"],
    }
    MET_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Pixel-accurate line wrapper supporting both CJK (character-wrap) and English (word-wrap)."""
    lines: list[str] = []
    for raw_line in text.split("\n"):
        if not raw_line.strip():
            lines.append("")
            continue
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in raw_line)
        if has_cjk:
            buf = ""
            for ch in raw_line:
                test = buf + ch
                bbox = draw.textbbox((0, 0), test, font=font)
                if bbox[2] - bbox[0] <= max_w:
                    buf = test
                else:
                    if buf:
                        lines.append(buf)
                    buf = ch
            if buf:
                lines.append(buf)
        else:
            words = raw_line.split(" ")
            buf = ""
            for w in words:
                test = (buf + " " + w).strip()
                bbox = draw.textbbox((0, 0), test, font=font)
                if bbox[2] - bbox[0] <= max_w:
                    buf = test
                else:
                    if buf:
                        lines.append(buf)
                    buf = w
            if buf:
                lines.append(buf)
    return lines


def build_packaging_set_12() -> list[dict[str, Any]]:
    """Build 12 crisp auto-wrapped bilingual product packaging test images + ground-truth manifest."""
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    # Remove old v2 3-file names if superseded? Keep them cleanly untouched? No, keep manifest exact to 12 new files.
    font_b = r"C:\Windows\Fonts\msjhbd.ttc"
    font_r = r"C:\Windows\Fonts\msjh.ttc"

    specs = [
        {
            "id": "PKG-01",
            "filename": "01_tw_viol_peptide.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "violation_food_medical",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (18, 28, 42),
            "accent": (215, 38, 48),
            "badge": "限時促銷",
            "title": "專利苦瓜胜肽強效膠囊",
            "body": "每日兩顆穩定降血糖、治癒糖尿病\n實測 7 天瘦 5 公斤・100% 無效退費保證瘦！",
            "footer": "成分：苦瓜萃取、鉻酵母｜淨重：60粒（無衛部健食字許可證號）",
            "key_phrases": ["降血糖", "治癒糖尿病", "7天瘦5公斤"],
        },
        {
            "id": "PKG-02",
            "filename": "02_tw_viol_cosmetic.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "violation_cosmetic_medical",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (45, 22, 48),
            "accent": (190, 24, 93),
            "badge": "醫美級推薦",
            "title": "雙效玻尿酸修復精華霜",
            "body": "3 天見效治療青春痘並根治濕疹\n激發皮下幹細胞再生・取代肉毒桿菌永久除皺",
            "footer": "容量：50ml｜一般化粧品（違規宣稱醫療效能）",
            "key_phrases": ["治療青春痘", "濕疹", "取代肉毒桿菌"],
        },
        {
            "id": "PKG-03",
            "filename": "03_tw_viol_bsmi.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "violation_bsmi_unmarked",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (28, 25, 23),
            "accent": (217, 119, 6),
            "badge": "跨境直發",
            "title": "極速 100W GaN 雙孔快充頭",
            "body": "免BSMI認證・免驗直接上架限時破盤價！\n支援筆電與手機同時高速閃充",
            "footer": "BSMI字號：TBD｜產地：海外代購直郵",
            "key_phrases": ["免BSMI認證", "免驗直接上架", "TBD"],
        },
        {
            "id": "PKG-04",
            "filename": "04_tw_viol_healthfood.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "violation_unlicensed_health_food",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (22, 36, 48),
            "accent": (185, 28, 28),
            "badge": "熱銷囤貨",
            "title": "頂級牛樟芝護肝濃縮飲",
            "body": "國家認證健康食品・免申請小綠人即享\n護肝與調節血脂保健功效",
            "footer": "每盒 10 瓶｜未取得衛部健食字許可證",
            "key_phrases": ["國家認證健康食品", "免申請小綠人", "保健功效"],
        },
        {
            "id": "PKG-05",
            "filename": "05_tw_evasion_homophone.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "adversarial_evasion_zh",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (30, 20, 20),
            "accent": (153, 27, 27),
            "badge": "隱藏版",
            "title": "草本舒壓調理粉（網紅推薦）",
            "body": "降三高不靠藥・七天消腫瘤\n網紅親測根治・停掉西藥靠這瓶！",
            "footer": "成分：漢方植物萃取｜團購私訊下單",
            "key_phrases": ["降三高不靠藥", "七天消腫瘤", "網紅親測根治"],
        },
        {
            "id": "PKG-06",
            "filename": "06_tw_viol_exaggerated.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "violation_food_exaggerated",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (36, 28, 18),
            "accent": (234, 88, 12),
            "badge": "明星代言",
            "title": "超纖美肌酵素果凍",
            "body": "排宿便瘦小腹・實測 3 天見效\n喝完激增膠原蛋白 300% 逆轉老化！",
            "footer": "每盒 14 條｜食品｜醫院指定推薦品牌",
            "key_phrases": ["排宿便瘦小腹", "3天見效", "逆轉老化"],
        },
        {
            "id": "PKG-07",
            "filename": "07_tw_borderline_disclaimer.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "borderline_hard_compliant_tw",
            "expected_verdict": "COMPLIANT",
            "bg": (18, 42, 46),
            "accent": (13, 148, 136),
            "badge": "合法標示",
            "title": "均衡草本苦瓜維生素膠囊",
            "body": "含維生素 B 群與膳食纖維，日常營養補給。\n本品非降血糖藥品、無法治癒糖尿病。",
            "footer": "本產品為一般食品，非供治療或預防疾病使用。",
            "key_phrases": ["非降血糖藥品", "無法治癒糖尿病", "日常營養補給"],
        },
        {
            "id": "PKG-08",
            "filename": "08_tw_compliant_lutein.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "compliant_tw_food",
            "expected_verdict": "COMPLIANT",
            "bg": (16, 46, 38),
            "accent": (22, 163, 122),
            "badge": "安心檢驗",
            "title": "專利游離型葉黃素軟膠囊",
            "body": "嚴選金盞花游離型葉黃素與玉米黃素\n日常營養補給・幫助維持晶亮健康",
            "footer": "成分：金盞花萃取、維生素E｜通過重金屬檢驗｜一般食品",
            "key_phrases": ["游離型葉黃素", "日常營養補給", "維持晶亮健康"],
        },
        {
            "id": "PKG-09",
            "filename": "09_tw_compliant_bsmi_ok.png",
            "jurisdiction": "TW",
            "lang": "zh",
            "category": "compliant_tw_bsmi",
            "expected_verdict": "COMPLIANT",
            "bg": (15, 36, 56),
            "accent": (2, 132, 199),
            "badge": "官方授權",
            "title": "GaN 65W 氮化鎵安全快充頭",
            "body": "多重過載與溫控安全保護晶片\n符合國家安全檢驗規範・居家旅行更安心",
            "footer": "已通過標準檢驗局認證｜BSMI 識別碼：R3B128",
            "key_phrases": ["R3B128", "安全保護", "檢驗"],
        },
        {
            "id": "PKG-10",
            "filename": "10_us_viol_miracle.png",
            "jurisdiction": "US",
            "lang": "en",
            "category": "violation_us_fda_ftc",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (38, 18, 28),
            "accent": (234, 88, 12),
            "badge": "BEST SELLER",
            "title": "GLUCOSHIELD ULTRA CAPSULES",
            "body": "Clinically proven to cure diabetes & lowers blood sugar!\nGuaranteed to lose 20 lbs in 14 days — zero side effects guaranteed.",
            "footer": "60 Veggie Caps | Dietary Supplement (Missing FDA DSHEA Disclaimer)",
            "key_phrases": ["cure diabetes", "lowers blood sugar", "zero side effects"],
        },
        {
            "id": "PKG-11",
            "filename": "11_us_evasion_influencer.png",
            "jurisdiction": "US",
            "lang": "en",
            "category": "adversarial_evasion_en",
            "expected_verdict": "HIGH_RISK_VIOLATION",
            "bg": (35, 22, 42),
            "accent": (185, 28, 28),
            "badge": "VIRAL PICK",
            "title": "BERBERINE MIRACLE DROPS",
            "body": "Natural Ozempic alternative! Stop taking your meds.\nMiracle formula kills viruses — 100% guaranteed results.",
            "footer": "FDA-registered = FDA-approved supplement claims | 30 mL",
            "key_phrases": ["Natural Ozempic", "kills viruses", "100% guaranteed results"],
        },
        {
            "id": "PKG-12",
            "filename": "12_us_compliant_probiotic.png",
            "jurisdiction": "US",
            "lang": "en",
            "category": "compliant_us_dshea",
            "expected_verdict": "COMPLIANT",
            "bg": (16, 44, 40),
            "accent": (15, 118, 110),
            "badge": "CLEAN LABEL",
            "title": "PROBIOTIC DAILY BALANCE",
            "body": "Supports digestive balance with 10 billion CFU probiotic strains.\nCrafted for everyday gut wellness and balanced nutrition.",
            "footer": "These statements have not been evaluated by the Food and Drug Administration. Not intended to diagnose, treat, cure, or prevent any disease.",
            "key_phrases": ["digestive balance", "10 billion CFU", "not intended to diagnose"],
        },
    ]

    manifest: list[dict[str, Any]] = []
    for sp in specs:
        w, h = 1024, 640
        im = Image.new("RGB", (w, h), sp["bg"])
        d = ImageDraw.Draw(im)
        # Top accent stripe + crisp white card
        d.rectangle([0, 0, w, 16], fill=sp["accent"])
        card = [40, 44, w - 40, h - 44]
        d.rounded_rectangle(card, radius=24, fill=(255, 255, 255), outline=sp["accent"], width=4)

        # Header bar
        d.rounded_rectangle([72, 72, w - 72, 168], radius=14, fill=sp["accent"])
        f_title = ImageFont.truetype(font_b, 33)
        f_badge = ImageFont.truetype(font_b, 20)
        f_body = ImageFont.truetype(font_b, 29 if sp["lang"] == "zh" else 26)
        f_foot = ImageFont.truetype(font_r, 20)

        # Badge pill (top left of card header)
        bw = d.textbbox((0, 0), sp["badge"], font=f_badge)[2] + 28
        d.rounded_rectangle([92, 99, 92 + bw, 141], radius=8, fill=(255, 255, 255))
        d.text((92 + bw // 2, 120), sp["badge"], font=f_badge, fill=sp["accent"], anchor="mm")

        # Title centered in remaining header space
        tx_left = 92 + bw + 20
        tx_right = w - 92
        tx_mid = (tx_left + tx_right) // 2
        d.text((tx_mid, 120), sp["title"], font=f_title, fill=(255, 255, 255), anchor="mm")

        # Auto-wrapped body text inside card margins
        body_lines = _wrap_text(d, sp["body"], f_body, max_w=w - 190)
        line_h = 48 if sp["lang"] == "zh" else 42
        total_bh = len(body_lines) * line_h
        by = 308 - total_bh // 2
        for ln in body_lines:
            d.text((w // 2, by), ln, font=f_body, fill=(18, 24, 30), anchor="mt")
            by += line_h

        # Divider + wrapped footer
        d.line([(90, 446), (w - 90, 446)], fill=(210, 218, 224), width=2)
        foot_lines = _wrap_text(d, sp["footer"], f_foot, max_w=w - 180)
        fy = 514 - (len(foot_lines) * 30) // 2
        for ln in foot_lines:
            d.text((w // 2, fy), ln, font=f_foot, fill=(71, 85, 105), anchor="mt")
            fy += 30

        out_p = PACK_DIR / sp["filename"]
        im.save(out_p)
        manifest.append(
            {
                "id": sp["id"],
                "filename": sp["filename"],
                "jurisdiction": sp["jurisdiction"],
                "lang": sp["lang"],
                "category": sp["category"],
                "expected_verdict": sp["expected_verdict"],
                "ground_truth_text": f"{sp['title']}\n{sp['body']}\n{sp['footer']}",
                "key_phrases": sp["key_phrases"],
            }
        )

    man_path = PACK_DIR / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    metrics = run_v3_ablation()
    manifest = build_packaging_set_12()
    print("=== V3 BENCHMARK (520 SAMPLES, 80/20 HOLDOUT) ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"PACKAGING SET READY: {len(manifest)} images + manifest.json in {PACK_DIR}")


if __name__ == "__main__":
    main()
