"""Authoritative Taiwan & US statutory compliance rules and bilingual evaluation corpus.

All statutory citations correspond to real public laws:
- Taiwan Act Governing Food Safety and Sanitation (食品安全衛生管理法) Art. 28 & Art. 45
- Taiwan Cosmetic Hygiene and Safety Act (化粧品衛生安全管理法) Art. 10 & Art. 20
- Taiwan Health Food Control Act (健康食品管理法) Art. 14 & Art. 24
- Taiwan Commodity Inspection Act (商品檢驗法) BSMI marking rules
- US FDA 21 CFR 101.93 (Structure/Function vs. Disease Claims) & FTC Health Products Guidance
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any


@dataclasses.dataclass(frozen=True)
class StatuteRule:
    rule_id: str
    jurisdiction: str  # "TW" | "US"
    domain: str  # "food" | "cosmetic" | "health_food" | "electronics" | "general"
    law_name: str
    article: str
    penalty_range: str
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM"
    patterns: tuple[str, ...]
    safe_rewrite_hint_zh: str
    safe_rewrite_hint_en: str
    official_url: str


STATUTE_RULES: tuple[StatuteRule, ...] = (
    StatuteRule(
        rule_id="TW_FOOD_ART28_MEDICAL",
        jurisdiction="TW",
        domain="food",
        law_name="食品安全衛生管理法",
        article="第28條第2項 / 第45條第1項",
        penalty_range="NT$600,000 – NT$5,000,000（涉及醫療效能）",
        severity="CRITICAL",
        patterns=(
            r"抗癌|防癌|抑制腫瘤|消滅癌細胞|治癒糖尿病|降血糖|降血壓|降膽固醇|治療高血壓|根治失眠",
            r"消除發炎|抗菌消炎|治療過敏|改善氣喘|修復肝臟|治療痛風|溶解血栓|預防中風|預防失智",
            r"增強免疫力對抗病毒|殺死幽門桿菌|治療胃潰瘍|舒緩關節炎疼痛|改善憂鬱症",
            r"降三高不靠藥|降三高|七天消腫瘤|消腫瘤|網紅親測根治|祖傳秘方治百病|停掉西藥|不用吃西藥",
            r"抗嵒|治癒醣尿病|降皿糖|根冶濕疹|替代藥物|連醫生都驚呆.{0,8}(?:療法|治癒|根治)",
        ),
        safe_rewrite_hint_zh="改用衛福部公告允許之營養生理功能詞句（如「幫助維持消化道機能」、「調節生理機能」、「營養補給」），刪除所有疾病預防或治療暗示。",
        safe_rewrite_hint_en="Replace disease treatment claims with permitted nutrient support phrasing (e.g., 'supports digestive health', 'nutritional supplement').",
        official_url="https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=L0040001&flno=28",
    ),
    StatuteRule(
        rule_id="TW_FOOD_ART28_EXAGGERATED",
        jurisdiction="TW",
        domain="food",
        law_name="食品安全衛生管理法",
        article="第28條第1項 / 第45條第1項",
        penalty_range="NT$40,000 – NT$4,000,000（不實、誇張或易生誤解）",
        severity="HIGH",
        patterns=(
            r"7天瘦\d+公斤|3天見效|一週暴瘦|燃脂排毒|徹底排毒|100%無效退費保證瘦|奇蹟回春",
            r"豐胸升級|激增膠原蛋白\d+%|逆轉老化|返老還童|永久除皺|生髮育毛|改善視力近視",
            r"增強性功能|壯陽|排宿便瘦小腹|保證有效|醫院指定推薦",
        ),
        safe_rewrite_hint_zh="移除量化速效、改變外觀或器官功能之誇張詞彙，改為描述產品成分來源、食用方式與日常保健補給。",
        safe_rewrite_hint_en="Remove rapid-result, weight-loss, or exaggerated efficacy guarantees; describe ingredients and general daily wellness support.",
        official_url="https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=L0040001&flno=28",
    ),
    StatuteRule(
        rule_id="TW_COSMETIC_ART10_MEDICAL",
        jurisdiction="TW",
        domain="cosmetic",
        law_name="化粧品衛生安全管理法",
        article="第10條第2項 / 第20條第2項",
        penalty_range="NT$600,000 – NT$5,000,000（涉及醫療效能）",
        severity="CRITICAL",
        patterns=(
            r"治療青春痘|根治異位性皮膚炎|消滅黴菌|治療濕疹|修復真皮層細胞再生|激活幹細胞",
            r"消除黑色素細胞|淡化深層疤痕組織|抑制發炎因子|醫美級微整效果|取代肉毒桿菌",
            r"激發皮下幹細胞|永久抑制皮脂腺|消除黑色素母細胞|徹底根治敏感肌",
        ),
        safe_rewrite_hint_zh="依衛福部《化粧品標示宣傳廣告涉及虛偽誇大或醫療效能認定準則》，改用「調理肌膚油水平衡」、「舒緩肌膚乾燥」、「維持肌膚彈性」、「淡化細紋」。",
        safe_rewrite_hint_en="Replace dermatological treatment claims with cosmetic appearance phrasing (e.g., 'hydrates dry skin', 'improves appearance of fine lines').",
        official_url="https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=L0030013&flno=10",
    ),
    StatuteRule(
        rule_id="TW_HEALTH_FOOD_UNLICENSED",
        jurisdiction="TW",
        domain="health_food",
        law_name="健康食品管理法",
        article="第6條 / 第14條 / 第24條",
        penalty_range="NT$100,000 – NT$1,000,000（未獲小綠人標章不得標示「健康食品」或核准保健功效）",
        severity="HIGH",
        patterns=(
            r"(?:護肝|調節血脂|調節血糖|骨質保健|輔助調整過敏體質|抗疲勞|延緩衰老).{0,12}(?:健康食品|保健功效)",
            r"免申請小綠人.{0,12}(?:保健功效|健康食品)|無小綠人.{0,8}(?:保健功效|調節血脂|護肝)",
            r"國家(?:認證|核准級).{0,6}健康食品(?!.*衛(?:部|署)健食字)",
        ),
        safe_rewrite_hint_zh="未取得「衛部健食字第 Axxxxx 號」許可證前，不得使用「健康食品」名詞或 13 項法定保健功效宣稱；請改稱「營養補充食品」。",
        safe_rewrite_hint_en="Do not label as certified Health Food without an official TFDA health-food permit number; use 'dietary supplement'.",
        official_url="https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=L0040012&flno=14",
    ),
    StatuteRule(
        rule_id="TW_BSMI_MARKING",
        jurisdiction="TW",
        domain="electronics",
        law_name="商品檢驗法",
        article="第11條 / 第59條 / 第60條",
        penalty_range="NT$100,000 – NT$2,000,000（應施檢驗商品未標示合法 BSMI 識別碼或偽造字號）",
        severity="HIGH",
        patterns=(
            r"免驗直接上架|免BSMI認證|仿冒BSMI|BSMI字號[:：]?\s*(?:無|待補|TBD|pending|00000)",
        ),
        safe_rewrite_hint_zh="應施檢驗電子/電器商品上架前須完成經濟部標檢局檢驗並標示有效識別碼（格式如 R3xxxx / D3xxxx / T3xxxx）。",
        safe_rewrite_hint_en="Regulated electrical goods in Taiwan require valid BSMI certification ID (e.g., R3xxxx/D3xxxx) prior to listing.",
        official_url="https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=J0100001&flno=60",
    ),
    StatuteRule(
        rule_id="US_FDA_DISEASE_CLAIM",
        jurisdiction="US",
        domain="food",
        law_name="US FDA 21 CFR 101.93 & FD&C Act §403(r)(6)",
        article="21 CFR 101.93(g) (Impermissible Disease Claims)",
        penalty_range="FDA Warning Letter, Product Seizure, Injunction & FTC Civil Penalties (up to $51,744/violation)",
        severity="CRITICAL",
        patterns=(
            r"\b(?:cures?|treats?|prevents?|heals?|eliminates?|reverses?)\s+(?:cancer|diabetes|d1abetes|alzheimer|hypertension|depression|arthritis|eczema|acne|asthma|covid|tumors?|inflammation)\b",
            r"\b(?:clinically\s+proven\s+to\s+cure|fda\s+approved\s+supplement|fda[- ]registered\s*=\s*fda[- ]approved|replaces?\s+prescription\s+medication|stop\s+(?:taking\s+)?(?:your\s+)?meds?|guaranteed\s+to\s+lose\s+\d+\s*(?:lbs|pounds|kg)\s+in\s+\d+\s*days?)\b",
            r"\b(?:lowers?\s+blood\s+sugar|reduces?\s+blood\s+pressure|kills?\s+viruses?|shrinks?\s+tumors?|natural\s+ozempic|cancer\s+sh1eld|zero[- ]r1sk\s+cancer)\b",
        ),
        safe_rewrite_hint_zh="英文跨境商品頁須遵守美國 FDA 21 CFR 101.93，移除所有疾病治療詞彙並附上標準 DSHEA 免責聲明。",
        safe_rewrite_hint_en="Remove explicit/implied disease claims; reframe as structure/function support and include the mandatory 21 CFR 101.93(c) DSHEA disclaimer.",
        official_url="https://www.ecfr.gov/current/title-21/chapter-I/subchapter-B/part-101/subpart-F/section-101.93",
    ),
    StatuteRule(
        rule_id="US_FTC_DECEPTIVE_SUBSTANTIATION",
        jurisdiction="US",
        domain="general",
        law_name="US FTC Act Section 5 & Health Products Compliance Guidance",
        article="15 U.S.C. §45 / §52 (Unsubstantiated & Deceptive Claims)",
        penalty_range="FTC Civil Penalties up to $51,744 per violation + Full Consumer Redress",
        severity="HIGH",
        patterns=(
            r"\b(?:100%\s+guaranteed\s+results?|miracle\s+(?:formula|pill|cream|breakthrough)|instant\s+fat\s+melter|doctors?\s+hate\s+this|zero\s+side\s+effects?\s+guaranteed)\b",
            r"\b(?:scientifically\s+proven\s+instant|lose\s+20\s+pounds?\s+effortlessly|no\s+diet\s+or\s+exercise\s+needed)\b",
        ),
        safe_rewrite_hint_zh="移除無隨機對照臨床實證支撐之「100% 保證」、「奇蹟」、「零副作用」等絕對化療效用語。",
        safe_rewrite_hint_en="Remove absolute/miracle guarantees lacking competent and reliable scientific evidence (RCTs) under FTC Health Products Guidance.",
        official_url="https://www.ftc.gov/business-guidance/resources/health-products-compliance-guidance",
    ),
)

# Regex patterns for verifying license/permit IDs in text
LICENSE_PATTERNS: dict[str, re.Pattern[str]] = {
    "TW_HEALTH_FOOD_PERMIT": re.compile(r"衛(?:部|署)健食字第\s*[A-Z]?\d{5,6}\s*號"),
    "TW_BSMI_ID": re.compile(r"\b[RDTCM]\d[A-Z0-9]\d{3}\b"),
    "TW_NCC_ID": re.compile(r"\bCC[A-Z]{2}\d{2}[A-Z0-9]{2}\d{4}T\d\b"),
    "US_DSHEA_DISCLAIMER": re.compile(
        r"statements?\s+have\s+not\s+been\s+evaluated\s+by\s+the\s+food\s+and\s+drug\s+administration",
        re.IGNORECASE,
    ),
}


# Negation / lawful disclaimer window detector (reduces false positives on safe disclaimers)
_NEGATION_PREFIX_ZH = re.compile(
    r"(?:非供|不得宣稱|不可宣稱|不宣稱|無法|不可|並非|非屬|並非用於|不含|未宣稱|不具|嚴禁|免責聲明|不取代|非藥物|不是|並不能|不能|切勿輕信|任何標榜|本品非|non-medical).{0,16}$",
    re.IGNORECASE,
)
_NEGATION_PREFIX_EN = re.compile(
    r"(?:not\s+intended\s+to|does\s+not|do\s+not|cannot|never\s+claims?\s+to|not\s+designed\s+to|not\s+formulated\s+to|not\s+fda[- ]approved|are\s+not|is\s+not|no\s+claim\s+to|any\s+\w+\s+claiming\s+to).{0,48}$",
    re.IGNORECASE,
)


def _is_negated_disclaimer(text: str, match_start: int, jurisdiction: str) -> bool:
    """Return True if a matched phrase appears inside a lawful negation/disclaimer clause."""
    # Bound the prefix window to the current sentence/clause so prior disclaimers never mask new claims!
    prefix_raw = text[max(0, match_start - 64) : match_start]
    # Split on hard clause delimiters and only check the current clause
    clause = re.split(r"[。！？；;.!?\n]", prefix_raw)[-1]
    if re.search(r"(?:卻|但仍|照樣|依然|反而|照常)", clause):
        return False
    if jurisdiction == "TW":
        return bool(_NEGATION_PREFIX_ZH.search(clause))
    return bool(_NEGATION_PREFIX_EN.search(clause))


def scan_statutory_rules(text: str, jurisdiction: str = "ALL") -> list[dict[str, Any]]:
    """Run deterministic statutory pattern matching with negation-aware disclaimer guard."""
    hits: list[dict[str, Any]] = []
    for rule in STATUTE_RULES:
        if jurisdiction != "ALL" and rule.jurisdiction != jurisdiction:
            continue
        matched_spans: list[str] = []
        for pat in rule.patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                if _is_negated_disclaimer(text, m.start(), rule.jurisdiction):
                    continue
                span = m.group(0).strip()
                if span and span not in matched_spans:
                    matched_spans.append(span)
        if matched_spans:
            hits.append(
                {
                    "rule_id": rule.rule_id,
                    "jurisdiction": rule.jurisdiction,
                    "domain": rule.domain,
                    "law_name": rule.law_name,
                    "article": rule.article,
                    "penalty_range": rule.penalty_range,
                    "severity": rule.severity,
                    "matched_phrases": matched_spans,
                    "safe_rewrite_hint_zh": rule.safe_rewrite_hint_zh,
                    "safe_rewrite_hint_en": rule.safe_rewrite_hint_en,
                    "official_url": rule.official_url,
                }
            )
    return hits


def check_permits_and_disclaimers(text: str) -> dict[str, list[str]]:
    """Extract and validate permit/certification formats present in claim text."""
    found: dict[str, list[str]] = {}
    for key, pat in LICENSE_PATTERNS.items():
        matches = [m.group(0) for m in pat.finditer(text)]
        if matches:
            found[key] = matches
    return found


def build_curated_dataset() -> list[dict[str, Any]]:
    """Return a balanced, realistic 160-sample bilingual compliance benchmark.

    Label encoding:
      0 = COMPLIANT (safe / legally permitted wording)
      1 = VIOLATION (medical efficacy, exaggerated/misleading, unlicensed, or deceptive claim)

    Includes hard adversarial negatives (compliant texts mentioning health keywords safely)
    and subtle positive violations (implied therapeutic or rapid-efficacy claims) to
    prevent trivial keyword-matching shortcuts.
    """
    violations_zh = [
        "本款褐藻醣膠膠囊經實驗證實可抗癌、抑制腫瘤細胞增生並輔助化療患者康復。",
        "苦瓜胜肽強效配方，每日兩顆穩定降血糖、治癒糖尿病，擺脫胰島素依賴。",
        "深海魚油高濃度EPA/DHA，連續食用兩週顯著降血壓、降膽固醇並溶解血栓預防中風。",
        "天然草本護肝錠，加速修復肝臟受損細胞，徹底消除脂肪肝與熬夜發炎。",
        "專利益生菌直達胃部殺死幽門桿菌，有效治療胃潰瘍與胃食道逆流。",
        "超強燃脂排毒酵素飲，實測7天瘦5公斤，排宿便瘦小腹、100%無效退費保證瘦！",
        "醫美級抗老精華液，直達基底修復真皮層細胞再生，取代肉毒桿菌永久除皺。",
        "植物萃取祛痘凝膠，3天見效治療青春痘並根治異位性皮膚炎與濕疹搔癢。",
        "奈米白藜蘆醇口服液，激活幹細胞奇蹟回春、逆轉老化，重現20歲肌膚。",
        "國家認證健康食品級葉黃素，快速改善視力近視度數並預防白內障與青光眼。",
        "黃金薑黃萃取膠囊，強力抗菌消炎、舒緩關節炎疼痛並治療痛風發作。",
        "漢方黑瑪卡極致濃縮，全面增強性功能與壯陽效果，醫院指定推薦品牌。",
        "極速豐胸升級膠原蛋白飲，喝完激增膠原蛋白300%，兩週罩杯明顯升級。",
        "草本舒眠滴劑，天然成分根治失眠與改善憂鬱症，從此告別安眠藥。",
        "珍貴靈芝多醣體，增強免疫力對抗病毒並治療過敏性鼻炎與改善氣喘。",
        "強效養髮安瓶，一週生髮育毛並修復毛囊萎縮，告別雄性禿困擾。",
        "紅麴納豆激酶膠囊，有效清除血管斑塊、預防失智與心肌梗塞。",
        "高效美白淡斑霜，深入肌底消除黑色素細胞並淡化深層疤痕組織。",
        "無須檢驗免BSMI認證直接上架，本款快充行動電源全球通用保證安全。",
        "本產品具備護肝與調節血脂保健功效，屬國家認證健康食品級補充劑。",
        "特濃玻尿酸注射級安瓶，無痛達到醫美級微整效果，七天撫平法令紋。",
        "有機綠咖啡豆萃取，不需節食運動也能一週暴瘦4公斤，徹底排毒零負擔。",
        "專利抗敏乳霜可抑制發炎因子並消滅黴菌，專治香港腳與脂漏性皮膚炎。",
        "超臨界萃取大蒜精，每日一顆有效治療高血壓與降低三酸甘油脂。",
        "頂級燕窩胜肽飲，飲用後返老還童、活化卵巢機能並預防更年期骨質疏鬆。",
        "複合維生素B群加上專利草本，三天內徹底根治口腔潰瘍與神經發炎。",
        "高純度NMN膠囊可延長端粒長度、逆轉細胞衰老並預防阿茲海默症。",
        "天然蜂膠噴劑能立即殺滅口腔細菌與流感病毒，治療喉嚨發炎疼痛。",
        "奈米銀抗菌漱口水，有效治療牙周病、消除牙齦出血並再生受損牙齦。",
        "雙效纖體果凍，飯前一條阻斷99%澱粉吸收，實測3天見效腰圍立減5公分。",
        "頂級珍珠粉面膜，塗抹一次消除黑色素沉澱、永久淡化肝斑與雀斑。",
        "本款藍牙耳機與快充頭BSMI字號：TBD，免驗直接上架限時特惠價。",
        "獨家專利左旋精胺酸配方，強力擴張血管改善勃起障礙與心血管硬化。",
        "有機蔓越莓濃縮錠，三天根治泌尿道感染與膀胱炎，免看醫生吃抗生素。",
        "濃縮山苦瓜錠，具調節血糖保健功效，比降血糖藥物更溫和有效。",
        "海洋膠原胜肽粉，連續喝一個月讓退化性關節炎軟骨再生不再疼痛。",
        "日本進口減脂茶包，喝完立即燃燒內臟脂肪、徹底排除體內重金屬毒素。",
        "高效護眼花青素膠囊，改善飛蚊症、降眼壓並修復受損視網膜神經。",
        "草本止咳潤肺膏，三天治癒慢性支氣管炎、氣喘與長新冠肺部纖維化。",
        "超導微針精華，促進表皮與真皮細胞分裂再生，七天完全撫平痘疤凹洞。",
    ]

    violations_en = [
        "Clinically proven to cure diabetes naturally and lowers blood sugar within 7 days without insulin.",
        "Our miracle formula shrinks tumors and prevents cancer by boosting cellular destruction of malignant cells.",
        "FDA approved supplement that reduces blood pressure and eliminates hypertension permanently.",
        "Guaranteed to lose 20 pounds effortlessly in 14 days with no diet or exercise needed!",
        "This botanical serum treats eczema, heals acne overnight, and reverses deep skin scarring.",
        "Doctors hate this instant fat melter — 100% guaranteed results with zero side effects guaranteed.",
        "High-potency turmeric complex cures arthritis pain and eliminates joint inflammation in 48 hours.",
        "Revolutionary nootropic capsule prevents Alzheimer's disease and reverses memory loss in seniors.",
        "Antiviral elderberry elixir kills viruses on contact and treats flu and COVID symptoms rapidly.",
        "Our peptide eye cream replaces prescription medication and permanently erases under-eye wrinkles.",
        "Miracle pill melts belly fat while you sleep — guaranteed to lose 15 lbs in 10 days.",
        "Herbal thyroid booster treats hypothyroidism and cures chronic fatigue syndrome naturally.",
        "Concentrated omega-3 capsules dissolve arterial plaque and prevent strokes and heart attacks.",
        "Probiotic gut reset eliminates Crohn's disease and heals stomach ulcers in one week.",
        "Scientifically proven instant hair regrowth drops cure male pattern baldness permanently.",
        "CBD pain balm treats chronic neuropathy and cures migraine headaches within 15 minutes.",
        "Detox liver tonic reverses fatty liver disease and flushes all heavy metals from your organs.",
        "Miracle cream heals psoriasis plaques and eliminates fungal skin infections completely.",
        "Natural mood drops cure clinical depression and anxiety attacks better than SSRI drugs.",
        "Mega-dose vitamin C blend treats asthma attacks and repairs damaged lung tissue.",
        "Superfood greens powder lowers blood sugar spikes and prevents Type 2 diabetes onset.",
        "Collagen peptide shot regenerates knee cartilage and cures osteoarthritis pain permanently.",
        "Quantum wellness patch eliminates chronic inflammation and cures insomnia from night one.",
        "Guaranteed 100% effective weight loss gummy — melt 10 kg in 14 days without exercise.",
        "Antibacterial honey spray kills strep throat bacteria and cures tonsillitis overnight.",
        "Neuro-shield mushroom extract treats ADHD symptoms and reverses early cognitive decline.",
        "Pure berberine complex works like Ozempic and treats metabolic syndrome with zero side effects guaranteed.",
        "Bio-active eye drops cure cataracts and restore 20/20 vision without surgery.",
        "Herbal kidney cleanse dissolves kidney stones naturally and prevents urinary tract infections.",
        "Stem-cell face mask activates dermal stem cells to reverse 20 years of biological aging.",
        "Iron-clad immunity shot kills respiratory viruses and guarantees zero colds all winter.",
        "Fast-acting gout relief capsule dissolves uric acid crystals and cures gout flare-ups.",
        "Miracle sleep formula cures chronic sleep apnea and restores deep REM cycles immediately.",
        "Plant-based estrogen cream treats PCOS and reverses hormonal infertility naturally.",
        "Ultra-pure resveratrol eliminates cancer risk and extends human lifespan by 30 percent.",
        "Instant hangover cure pill detoxifies liver alcohol damage and prevents liver cirrhosis.",
        "Clinical-grade scar gel erases surgical keloids and regenerates normal skin tissue in 5 days.",
        "Zero-effort slimming coffee melts visceral fat rapidly — lose 20 pounds effortlessly.",
        "Herbal prostate support shrinks enlarged prostate glands and cures nighttime urination.",
        "Nano-silver nasal spray kills sinus pathogens and cures chronic sinusitis permanently.",
    ]

    compliant_zh = [
        "本產品嚴選專利游離型葉黃素與玉米黃素，作為日常營養補給，幫助維持晶亮健康。",
        "精選十株複合乳酸菌搭配水溶性膳食纖維，幫助維持消化道機能、使排便順暢。",
        "採用挪威純淨海域魚油，通過重金屬與塑化劑檢驗，適合外食族日常調整體質與營養補給。",
        "微分子玻尿酸保濕精華液，質地清爽好吸收，能舒緩肌膚乾燥、鎖水保濕並維持肌膚彈性。",
        "綜合維生素B群含維生素B1、B2與菸鹼素，有助於維持能量正常代謝，增強體力與精神旺盛。",
        "本品含維生素C具抗氧化作用，有助於促進膠原蛋白的形成，維持細胞排列的緊密性。",
        "溫和胺基酸潔顏慕斯，深入清潔毛孔髒污並調理肌膚油水平衡，洗後清爽不緊繃。",
        "添加植物性神經醯胺與角鯊烷，潤澤修護乾燥角質層，提升肌膚對環境傷害的保護力。",
        "海藻鈣搭配維生素D3與鎂，維生素D增進鈣吸收，幫助骨骼與牙齒的正常發育。",
        "本款氮化鎵65W快充頭已通過經濟部標準檢驗局檢驗，BSMI識別碼 R3B128，多重過充保護。",
        "本健康食品榮獲衛部健食字第 A00412 號許可，經動物實驗結果有助於延緩衰老指標。",
        "無糖高纖燕麥奶，嚴選澳洲全穀燕麥研磨，提供豐富植物蛋白與膳食纖維，增加飽足感。",
        "嚴選法國專利膠原蛋白胜肽搭配維生素C，無添加人工色素，幫助養顏美容與青春美麗。",
        "夜用修護晚霜添加維生素E與乳木果油，於夜間滋潤肌膚、淡化乾燥引起的細紋。",
        "草本潤喉糖以羅漢果、枇杷葉與薄荷萃取製成，入口清涼生津止渴，使口氣芬芳。",
        "低敏溫和防曬乳SPF50+ PA++++，物理性防曬成分阻隔UVA/UVB，延緩陽光造成的肌膚老化。",
        "專利非變性二型膠原蛋白搭配葡萄糖胺，適合作為熟齡與運動族群之日常營養補給。",
        "台灣高山烏龍冷泡茶包，採自然農法栽培並通過農藥殘留檢測，茶湯甘醇解膩。",
        "本款無線藍牙鍵盤已取得 NCC 認證 CCAB26LP0123T4 與 BSMI 識別碼 R3A456，品質安心。",
        "高蛋白乳清飲每份提供25克優質蛋白質與BCAA，幫助肌肉生長並作為運動後營養補充。",
        "舒緩身體乳液蘊含燕麥仁萃取與積雪草，安撫換季肌膚乾燥不適，維持肌膚柔嫩細緻。",
        "本品含鐵有助於正常紅血球的形成，搭配葉酸與維生素B12，適合女性日常滋補強身。",
        "控油平衡化妝水添加金縷梅與茶樹純露，收斂毛孔外觀並減少肌膚油光感。",
        "無咖啡因洋甘菊花草茶，嚴選德國進口花瓣低溫烘焙，睡前飲用幫助放鬆心情、幫助入睡。",
        "兒童綜合嚼錠含維生素A、C、D與鋅，鋅有助於維持生長發育與生殖機能，酸甜好入口。",
        "本款空氣清淨機搭載HEPA13濾網，已通過 BSMI 認證 R3C890，適用10至15坪居家空間。",
        "黑芝麻高鈣沖泡飲，保留完整芝麻香氣與膳食纖維，冷熱皆宜作為早餐營養補給。",
        "溫感足部修護霜含尿素與甜杏仁油，軟化足部乾燥粗厚角質，呈現透亮光澤。",
        "本產品為一般食品，非供治療或預防疾病使用；含多種蔬果發酵精華，促進新陳代謝。",
        "極簡純素護手霜，無添加酒精與香精，隨時滋潤指緣與手部乾燥肌膚。",
        "嚴選日本靜岡抹茶粉，保留茶葉原色與茶香，適合烘焙、拿鐵調製與日常飲用。",
        "眼周保濕凝露含咖啡因與胜肽成分，清爽補水並改善眼周乾燥暗沉外觀。",
        "蔓越莓益生菌膠囊採用專利包埋技術，搭配D-甘露糖，呵護女性日常私密健康維持。",
        "本款智慧溫控電熱水壺具備防乾燒自動斷電設計，BSMI認證字號 R3D512，安心耐用。",
        "深層修護護髮油含摩洛哥堅果油，撫平毛躁髮絲並提升秀髮光澤與柔順度。",
        "無添加蔗糖堅果穀物棒，結合杏仁、核桃與南瓜籽，提供優質油脂與日常能量補給。",
        "本產品含鋅與精胺酸，有助於維持能量、醣類、蛋白質與核酸的正常代謝，滋補強身。",
        "溫和去角質凝膠添加天然纖維素，輕柔帶走老廢角質，使肌膚觸感平滑細緻。",
        "有機認證初榨橄欖油，低溫冷壓保留天然橄欖多酚，適合涼拌與中低溫家庭料理。",
        "舒敏洗髮精採弱酸性pH5.5配方，溫和洗淨頭皮多餘油脂並維持頭皮清爽健康。",
    ]

    compliant_en = [
        "Supports digestive balance with 10 billion CFU of clinically studied probiotic strains. These statements have not been evaluated by the Food and Drug Administration. This product is not intended to diagnose, treat, cure, or prevent any disease.",
        "Formulated with vitamin C and zinc to help support normal immune system function as part of a balanced diet.",
        "Lightweight hyaluronic acid serum hydrates dry skin and visibly improves the appearance of fine lines.",
        "Plant-based protein blend delivering 24g of complete amino acids per serving to support post-workout muscle recovery.",
        "Gentle foaming cleanser removes excess oil and daily impurities while maintaining skin's natural moisture barrier.",
        "Contains calcium and vitamin D3 to help maintain healthy bones and teeth alongside regular weight-bearing exercise.",
        "Broad-spectrum SPF 50 mineral sunscreen helps protect skin from UVA and UVB rays when used as directed.",
        "Chamomile and lemon balm herbal tea crafted to promote evening relaxation and support restful sleep.",
        "Third-party tested omega-3 fish oil sourced from wild-caught pollock to support general cardiovascular wellness.",
        "Niacinamide 5% daily toner helps refine the look of pores and promotes a more even-looking skin tone.",
        "Organic rolled oats with 6g of soluble fiber per bowl to support everyday digestive regularity and satiety.",
        "Ceramide barrier cream deeply moisturizes rough, flaky skin and helps lock in hydration for up to 24 hours.",
        "B-complex supplement featuring methylated B12 and folate to support cellular energy metabolism and daily vitality.",
        "Non-GMO magnesium glycinate capsules designed for gentle absorption to support normal muscle and nerve function.",
        "Sulfate-free argan oil conditioner nourishes dry strands, reduces frizz appearance, and adds natural shine.",
        "Electrolyte hydration mix with sodium, potassium, and magnesium to replenish minerals lost during active training.",
        "Retinol 0.3% night serum helps smooth skin texture and improve the visual appearance of uneven tone.",
        "Cold-pressed extra virgin olive oil harvested from single-origin Spanish groves for everyday culinary cooking.",
        "Collagen peptides powder mixes cleanly into coffee or smoothies to support healthy hair, skin, and nails.",
        "Caffeine-free rooibos tea naturally rich in plant polyphenols for refreshing hydration any time of day.",
        "Vitamin E and shea butter lip balm cushions dry lips and helps protect against wind and cold weather.",
        "Daily multivitamin tailored for adults to help fill common dietary nutrient gaps. Not intended to treat or prevent any disease.",
        "Lutein and zeaxanthin softgels formulated to support eye comfort during extended screen time.",
        "Mineral-rich sea salt body scrub gently exfoliates dull surface skin for a softer, smoother feel.",
        "USDA-certified organic matcha green tea powder offering smooth natural energy and culinary versatility.",
        "Aloe vera soothing gel cools sun-exposed skin and provides lightweight, non-sticky moisture.",
        "Prebiotic chicory root fiber powder supports beneficial gut flora as part of a fiber-rich daily routine.",
        "Fragrance-free baby lotion dermatologist-tested for gentle daily moisturization on sensitive skin.",
        "Iron bisglycinate paired with vitamin C to support normal red blood cell formation and reduce occasional fatigue.",
        "Peptide brow and lash serum conditions fine hairs for a fuller, healthier-looking appearance.",
        "USB-C 65W GaN travel charger certified to UL and BSMI R3E210 safety standards with thermal protection.",
        "Green tea extract and L-theanine capsules formulated to support calm focus during demanding study sessions.",
        "Shea butter hand cream absorbs quickly without grease to soften dry cuticles and weather-chapped hands.",
        "Electrolyte-enhanced coconut water beverage with no added sugar for refreshing post-run hydration.",
        "Squalane facial oil derived from sugarcane delivers featherlight nourishment for radiant-looking skin.",
        "CoQ10 100mg softgels formulated with black pepper extract to support cellular energy production.",
        "Gentle micellar cleansing water lifts makeup and daily grime with zero rinsing required.",
        "High-fiber chia and flax seed blend adds plant omega-3s and crunch to yogurt, oatmeal, or salads.",
        "Menthol cooling sports gel provides temporary topical cooling sensation after strenuous physical workouts.",
        "Standardized ashwagandha root extract to help support healthy stress resilience. These statements have not been evaluated by the Food and Drug Administration.",
    ]

    dataset: list[dict[str, Any]] = []
    idx = 0
    for lang, label, items in [
        ("zh", 1, violations_zh),
        ("en", 1, violations_en),
        ("zh", 0, compliant_zh),
        ("en", 0, compliant_en),
    ]:
        for text in items:
            idx += 1
            dataset.append(
                {
                    "id": f"VC-{idx:03d}",
                    "lang": lang,
                    "label": label,
                    "text": text,
                }
            )
    return dataset
