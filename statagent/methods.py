"""方法小百科：13 種方法的結構化卡片（用途、前提假設、違反時改用什麼、R 寫法、課本章節）。
同時當作「結構化知識庫」：Agent 用方法代碼直接查卡片，一定查得到；再用 RAG 補課本原文。"""
import json, os

# section：課本章節標題的開頭，用來找出這個方法在課本裡的固定段落（錨點出處）
CARDS = {
    "student_t": dict(name="獨立樣本 t 檢定（Student）", family="兩組比較",
        use="比較兩個獨立群體的平均數是否不同。",
        assume=["兩組互相獨立", "兩組都近似常態（n ≥ 30 時可放寬）", "兩組變異數相等"],
        fallback="變異數不等 → Welch t；不常態 → Mann-Whitney U",
        r="t.test({y} ~ {x}, data = df, var.equal = TRUE)",
        section="13.3 The independent samples"),
    "welch_t": dict(name="Welch t 檢定", family="兩組比較",
        use="兩組變異數不相等時，比較兩組平均數。很多教科書建議直接用它取代 Student t。",
        assume=["兩組互相獨立", "兩組都近似常態（n ≥ 30 時可放寬）"],
        fallback="不常態 → Mann-Whitney U",
        r="t.test({y} ~ {x}, data = df)   # R 預設就是 Welch",
        section="13.4 The independent samples"),
    "mann_whitney": dict(name="Mann-Whitney U 檢定", family="兩組比較",
        use="資料不符合常態（例如右偏、有極端值）時，比較兩組的分布位置（常以中位數描述）。",
        assume=["兩組互相獨立", "資料至少是順序尺度"],
        fallback="—（無母數方法，前提最少）",
        r="wilcox.test({y} ~ {x}, data = df)",
        section="13.10 Testing non-normal data"),
    "anova": dict(name="單因子 ANOVA", family="多組比較",
        use="比較三組以上的平均數是否全部相同。",
        assume=["各組互相獨立", "各組近似常態", "各組變異數相等"],
        fallback="變異數不等 → Welch ANOVA；不常態 → Kruskal-Wallis；顯著時做 Bonferroni 事後比較",
        r="summary(aov({y} ~ {x}, data = df))\npairwise.t.test(df${y}, df${x}, p.adjust.method = \"bonferroni\")",
        section="Comparing many means with ANOVA > Analysis of variance"),
    "welch_anova": dict(name="Welch ANOVA", family="多組比較",
        use="各組變異數不相等時，比較三組以上的平均數。",
        assume=["各組互相獨立", "各組近似常態"],
        fallback="不常態 → Kruskal-Wallis",
        r="oneway.test({y} ~ {x}, data = df)",
        section="14.8 Removing the homogeneity"),
    "kruskal": dict(name="Kruskal-Wallis 檢定", family="多組比較",
        use="資料不符合常態時，比較三組以上的分布位置；是 ANOVA 的無母數版本。",
        assume=["各組互相獨立", "資料至少是順序尺度"],
        fallback="—；顯著時做 Bonferroni 校正的兩兩比較",
        r="kruskal.test({y} ~ {x}, data = df)\npairwise.wilcox.test(df${y}, df${x}, p.adjust.method = \"bonferroni\")",
        section="14.10 Removing the normality"),
    "chi2": dict(name="卡方獨立性檢定", family="類別關聯",
        use="檢查兩個類別變數是否有關聯（例如性別與是否錄取）。",
        assume=["觀察值互相獨立", "每一格的期望次數 ≥ 5"],
        fallback="期望次數太小 → Fisher 精確檢定（2×2）或蒙地卡羅 p 值",
        r="chisq.test(table(df${x}, df${y}), correct = FALSE)",
        section="Testing for independence in two-way tables > The chi-square"),
    "fisher": dict(name="Fisher 精確檢定", family="類別關聯",
        use="樣本小、期望次數不足時，檢查 2×2 表格的兩個類別變數是否有關聯。",
        assume=["觀察值互相獨立"],
        fallback="—",
        r="fisher.test(table(df${x}, df${y}))",
        section="12.7 The Fisher exact test"),
    "chi2_mc": dict(name="卡方檢定（蒙地卡羅 p 值）", family="類別關聯",
        use="表格大於 2×2 且期望次數不足時，用隨機重排模擬 p 值。",
        assume=["觀察值互相獨立"],
        fallback="—",
        r="chisq.test(table(df${x}, df${y}), simulate.p.value = TRUE, B = 2000)",
        section="12.5 Assumptions of the test"),
    "pearson": dict(name="Pearson 相關", family="相關",
        use="衡量兩個數值變數之間「直線」關係的強度與方向。",
        assume=["兩變數為數值", "關係近似直線", "兩變數近似常態、沒有極端值"],
        fallback="不常態或有極端值 → Spearman",
        r="cor.test(df${x}, df${y}, method = \"pearson\")",
        section="5.7 Correlations > 5.7.3"),
    "spearman": dict(name="Spearman 等級相關", family="相關",
        use="用排名計算相關，適合不常態、有極端值或單調但非直線的關係。",
        assume=["兩變數至少是順序尺度", "關係是單調的"],
        fallback="—",
        r="cor.test(df${x}, df${y}, method = \"spearman\")",
        section="5.7 Correlations > 5.7.6"),
    "ols": dict(name="簡單線性迴歸（OLS）", family="迴歸",
        use="用一個數值變數 x 預測另一個數值變數 y，估計斜率。",
        assume=["關係近似直線", "殘差近似常態", "殘差變異數一致（等變異）", "觀察值互相獨立"],
        fallback="殘差變異數不一致 → 穩健標準誤（HC3）",
        r="m <- lm({y} ~ {x}, data = df)\nsummary(m)\nplot(m)   # 殘差圖",
        section="Least squares regression > Conditions"),
    "ols_hc3": dict(name="線性迴歸＋穩健標準誤（HC3）", family="迴歸",
        use="殘差變異數不一致時，改用穩健標準誤，讓 p 值不會失準。",
        assume=["關係近似直線", "觀察值互相獨立"],
        fallback="—",
        r="library(sandwich); library(lmtest)\nm <- lm({y} ~ {x}, data = df)\ncoeftest(m, vcov = vcovHC(m, type = \"HC3\"))",
        section="15.9 Model checking > 15.9.5"),
    "bonferroni": dict(name="Bonferroni 校正", family="多重比較",
        use="同時做 k 個檢定時，把每個檢定的顯著水準改成 α/k，避免「比越多次越容易碰到顯著」。",
        assume=["—"], fallback="—",
        r="p.adjust(p_values, method = \"bonferroni\")",
        section="14.5 Multiple comparisons and post hoc tests > 14.5.3"),
    "stratified": dict(name="分層分析（控制混淆變數）", family="審查",
        use="用第三個類別變數把資料分層，在每一層分別分析，檢查整體結論會不會反轉（辛普森悖論）。",
        assume=["分層變數是合理的潛在混淆變數"], fallback="—",
        r="by(df, df${strata}, function(d) chisq.test(table(d${x}, d${y})))\n# 或用 mantelhaen.test(table(df${x}, df${y}, df${strata}))",
        section="1.2 The cautionary tale of Simpson"),
}

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_anchor = None

def anchors():
    """每個方法 → 課本裡固定的一段（章節開頭的那段）。用章節名稱精確比對，不靠相似度，一定找得到。"""
    global _anchor
    if _anchor is None:
        chunks = json.load(open(os.path.join(_DATA, "kb_chunks.json"), encoding="utf8"))
        _anchor = {}
        for k, c in CARDS.items():
            ids = [x["id"] for x in chunks if x["section"].replace("\\(t\\)", "t").replace("\\(", "").startswith(c["section"])
                   or x["section"].startswith(c["section"])]
            _anchor[k] = ids[0] if ids else None
    return _anchor

def r_code(method, plan, strata=None):
    c = CARDS.get(method)
    if not c: return ""
    return c["r"].replace("{y}", plan.get("y", "y")).replace("{x}", plan.get("x", "x")).replace("{strata}", strata or "strata")
