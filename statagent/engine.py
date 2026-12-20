"""統計引擎：檢查前提假設、依「寫死的規則」選擇方法、執行檢定。
LLM 不能改變這裡的決定——這是整個 Agent 裡「不交給機率」的部分。"""
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan

ALPHA = 0.05
TYPES = ["two_group", "multi_group", "categorical", "correlation", "regression"]

# 每個方法 → 課本裡應該查得到的關鍵字（規則：用了某方法，就必須附上它的出處）
METHOD_INFO = {
    "student_t":     {"name": "獨立樣本 t 檢定（Student）", "query": "two sample t-test difference of two means conditions"},
    "welch_t":       {"name": "Welch t 檢定", "query": "Welch t-test unequal variances"},
    "mann_whitney":  {"name": "Mann-Whitney U 檢定", "query": "Wilcoxon rank sum Mann-Whitney test non-normal data two sample"},
    "anova":         {"name": "單因子 ANOVA", "query": "one-way ANOVA comparing many means conditions"},
    "welch_anova":   {"name": "Welch ANOVA", "query": "ANOVA homogeneity of variance Welch one-way test"},
    "kruskal":       {"name": "Kruskal-Wallis 檢定", "query": "Kruskal-Wallis test removing the normality assumption"},
    "chi2":          {"name": "卡方獨立性檢定", "query": "chi-square test of independence two-way table expected counts"},
    "fisher":        {"name": "Fisher 精確檢定", "query": "Fisher exact test small expected frequencies"},
    "chi2_mc":       {"name": "卡方檢定（蒙地卡羅 p 值）", "query": "chi-square test expected frequencies too small"},
    "pearson":       {"name": "Pearson 相關", "query": "Pearson correlation coefficient linear relationship"},
    "spearman":      {"name": "Spearman 等級相關", "query": "Spearman rank correlation"},
    "ols":           {"name": "簡單線性迴歸（OLS）", "query": "simple linear regression least squares conditions residuals"},
    "ols_hc3":       {"name": "線性迴歸＋穩健標準誤（HC3）", "query": "regression assumptions homogeneity of variance residuals checking"},
    "bonferroni":    {"name": "Bonferroni 校正", "query": "multiple comparisons Bonferroni correction"},
    "stratified":    {"name": "分層分析（控制混淆變數）", "query": "Simpson's paradox confound"},
}

def profile(df: pd.DataFrame):
    cols = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s) and s.nunique() > 7
        info = {"name": c, "type": "numeric" if num else "categorical",
                "n": int(s.notna().sum()), "missing": int(s.isna().sum())}
        if num:
            info.update(mean=round(float(s.mean()), 3), sd=round(float(s.std()), 3),
                        min=float(s.min()), max=float(s.max()))
        else:
            vc = s.value_counts()
            info.update(levels=[str(v) for v in vc.index[:12]], n_levels=int(len(vc)))
        cols.append(info)
    return {"n_rows": int(len(df)), "columns": cols}

def _normal_check(x, label):
    """OpenIntro 的規則：n < 30 要求近似常態；n ≥ 30 只要沒有極端離群值／嚴重偏態即可（CLT）。
    這裡用 Shapiro-Wilk（n ≤ 5000）＋偏態係數，兩條規則寫死。"""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    n = len(x)
    sw_p = float(stats.shapiro(x).pvalue) if 3 <= n <= 5000 else None
    skew = float(stats.skew(x)) if n >= 3 else 0.0
    if n < 30:
        ok = sw_p is not None and sw_p > ALPHA
        rule = "n < 30：需通過 Shapiro-Wilk 常態檢定（p > 0.05）"
    else:
        ok = abs(skew) < 1 or (sw_p is not None and sw_p > ALPHA)
        rule = "n ≥ 30：中央極限定理可放寬，但偏態係數需 |skew| < 1"
    return {"check": f"常態性：{label}", "n": n, "shapiro_p": None if sw_p is None else round(sw_p, 4),
            "skew": round(skew, 3), "passed": bool(ok), "rule": rule}

def _p(p): return float(p)

def _plan_cols(df, plan):
    need = [plan.get(k) for k in ("y", "x") if plan.get(k)]
    for c in need:
        if c not in df.columns: raise ValueError(f"找不到欄位：{c}")
    return need

def run(df: pd.DataFrame, plan: dict):
    """plan = {"type":..., "y":..., "x":...}
    two_group/multi_group: y=數值, x=分組；categorical: y, x 都是類別；
    correlation/regression: y, x 都是數值（regression 的 y 為反應變數）。"""
    t = plan["type"]
    if t not in TYPES: raise ValueError(f"不支援的問題類型：{t}")
    cols = _plan_cols(df, plan)
    d = df[cols].dropna()
    out = {"type": t, "plan": plan, "n_used": int(len(d)), "checks": [], "suppressed": [], "switched": None}
    fn = {"two_group": _two_group, "multi_group": _multi_group, "categorical": _categorical,
          "correlation": _correlation, "regression": _regression}[t]
    fn(d, plan, out)
    out["methods_used"] = [out["method"]] + (["bonferroni"] if out.get("posthoc") else [])
    out["method_name"] = METHOD_INFO[out["method"]]["name"]
    return out

def _gate(out, original, reason, new):
    """規則 R1：前提假設沒過 → 原方法的結果不准輸出，強制換方法。"""
    out["suppressed"].append({"method": original, "method_name": METHOD_INFO[original]["name"], "reason": reason})
    out["switched"] = {"from": original, "to": new, "reason": reason}

def _two_group(d, plan, out):
    y, g = plan["y"], plan["x"]
    if not pd.api.types.is_numeric_dtype(d[y]): raise ValueError(f"{y} 不是數值變數，不能比較平均數")
    lv = list(d[g].astype(str).value_counts().index)
    if len(lv) != 2: raise ValueError(f"{g} 有 {len(lv)} 組，兩組比較需要剛好 2 組（請改用 multi_group）")
    a = d[d[g].astype(str) == lv[0]][y].values; b = d[d[g].astype(str) == lv[1]][y].values
    if min(len(a), len(b)) < 3: raise ValueError("每組至少需要 3 筆資料")
    ca, cb = _normal_check(a, lv[0]), _normal_check(b, lv[1])
    lev = stats.levene(a, b, center="median")
    cv = {"check": "變異數同質（Levene）", "p": round(_p(lev.pvalue), 4), "passed": bool(lev.pvalue > ALPHA),
          "rule": "p > 0.05 才視為變異數相等"}
    out["checks"] += [ca, cb, cv]
    out["groups"] = {lv[0]: _desc(a), lv[1]: _desc(b)}
    if ca["passed"] and cb["passed"]:
        if cv["passed"]:
            r = stats.ttest_ind(a, b, equal_var=True); out["method"] = "student_t"
        else:
            _gate(out, "student_t", "兩組變異數不相等", "welch_t")
            r = stats.ttest_ind(a, b, equal_var=False); out["method"] = "welch_t"
        sp = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
        out["result"] = {"statistic": round(float(r.statistic), 3), "p": _p(r.pvalue),
                         "effect": {"name": "Cohen's d", "value": round(float((a.mean()-b.mean())/sp), 3)},
                         "direction": f"{lv[0]} {'>' if a.mean()>b.mean() else '<'} {lv[1]}（平均數）"}
    else:
        bad = [c["check"].split("：")[1] for c in (ca, cb) if not c["passed"]]
        _gate(out, "student_t", f"常態假設不成立（{', '.join(bad)}）", "mann_whitney")
        r = stats.mannwhitneyu(a, b, alternative="two-sided"); out["method"] = "mann_whitney"
        rb = 1 - 2*float(r.statistic)/(len(a)*len(b))
        out["result"] = {"statistic": round(float(r.statistic), 1), "p": _p(r.pvalue),
                         "effect": {"name": "rank-biserial r", "value": round(-rb, 3)},
                         "direction": f"{lv[0]} {'>' if np.median(a)>np.median(b) else '<'} {lv[1]}（中位數）"}
    out["significant"] = out["result"]["p"] < ALPHA

def _multi_group(d, plan, out):
    y, g = plan["y"], plan["x"]
    if not pd.api.types.is_numeric_dtype(d[y]): raise ValueError(f"{y} 不是數值變數")
    lv = list(d[g].astype(str).value_counts().index)
    if len(lv) < 3: raise ValueError(f"{g} 只有 {len(lv)} 組，請改用 two_group")
    if len(lv) > 12: raise ValueError(f"{g} 有 {len(lv)} 組，太多了，請確認是不是類別變數")
    arrs = [d[d[g].astype(str) == l][y].values for l in lv]
    lv, arrs = zip(*[(l, a) for l, a in zip(lv, arrs) if len(a) >= 3])
    checks = [_normal_check(a, l) for l, a in zip(lv, arrs)]
    lev = stats.levene(*arrs, center="median")
    cv = {"check": "變異數同質（Levene）", "p": round(_p(lev.pvalue), 4), "passed": bool(lev.pvalue > ALPHA),
          "rule": "p > 0.05 才視為變異數相等"}
    out["checks"] += checks + [cv]
    out["groups"] = {l: _desc(a) for l, a in zip(lv, arrs)}
    normal = all(c["passed"] for c in checks)
    if normal and cv["passed"]:
        r = stats.f_oneway(*arrs); out["method"] = "anova"
        ss_b = sum(len(a)*(a.mean()-np.concatenate(arrs).mean())**2 for a in arrs)
        ss_t = ((np.concatenate(arrs)-np.concatenate(arrs).mean())**2).sum()
        out["result"] = {"statistic": round(float(r.statistic), 3), "p": _p(r.pvalue),
                         "effect": {"name": "η²", "value": round(float(ss_b/ss_t), 3)}}
        pair = lambda a, b: stats.ttest_ind(a, b, equal_var=False).pvalue
    elif normal:
        _gate(out, "anova", "各組變異數不相等", "welch_anova")
        from statsmodels.stats.oneway import anova_oneway
        r = anova_oneway([np.asarray(a, float) for a in arrs], use_var="unequal"); out["method"] = "welch_anova"
        out["result"] = {"statistic": round(float(r.statistic), 3), "p": _p(r.pvalue), "effect": None}
        pair = lambda a, b: stats.ttest_ind(a, b, equal_var=False).pvalue
    else:
        bad = [c["check"].split("：")[1] for c in checks if not c["passed"]]
        _gate(out, "anova", f"常態假設不成立（{', '.join(bad)}）", "kruskal")
        r = stats.kruskal(*arrs); out["method"] = "kruskal"
        n = sum(len(a) for a in arrs)
        out["result"] = {"statistic": round(float(r.statistic), 3), "p": _p(r.pvalue),
                         "effect": {"name": "ε²", "value": round(float(r.statistic/(n-1)), 3)}}
        pair = lambda a, b: stats.mannwhitneyu(a, b).pvalue
    out["significant"] = out["result"]["p"] < ALPHA
    if out["significant"]:   # 規則 R3：事後兩兩比較必須做 Bonferroni 校正
        k = len(arrs)*(len(arrs)-1)//2; rows = []
        for i in range(len(arrs)):
            for j in range(i+1, len(arrs)):
                p = float(pair(arrs[i], arrs[j]))
                rows.append({"pair": f"{lv[i]} vs {lv[j]}", "p_raw": p, "p_bonf": min(1.0, p*k),
                             "significant": p*k < ALPHA})
        out["posthoc"] = {"n_comparisons": k, "alpha_each": ALPHA/k, "pairs": rows}

def _categorical(d, plan, out):
    y, x = plan["y"], plan["x"]
    tab = pd.crosstab(d[x].astype(str), d[y].astype(str))
    if tab.shape[0] < 2 or tab.shape[1] < 2: raise ValueError("兩個變數都至少要有 2 個類別")
    if tab.shape[0] > 15 or tab.shape[1] > 15: raise ValueError("類別太多，請確認變數是否為類別變數")
    chi = stats.chi2_contingency(tab, correction=False)
    exp = chi.expected_freq; low = float((exp < 5).mean())
    ce = {"check": "期望次數", "min_expected": round(float(exp.min()), 2), "share_below_5": round(low, 3),
          "passed": bool(exp.min() >= 5), "rule": "每一格的期望次數都要 ≥ 5（OpenIntro 的條件）"}
    out["checks"].append(ce); out["table"] = tab.to_dict()
    n = tab.values.sum(); k = min(tab.shape)
    cramer = float(np.sqrt(chi.statistic/(n*(k-1))))
    if ce["passed"]:
        out["method"] = "chi2"
        out["result"] = {"statistic": round(float(chi.statistic), 3), "df": int(chi.dof), "p": _p(chi.pvalue),
                         "effect": {"name": "Cramér's V", "value": round(cramer, 3)}}
    elif tab.shape == (2, 2):
        _gate(out, "chi2", f"有格子期望次數 < 5（最小 {ce['min_expected']}）", "fisher")
        r = stats.fisher_exact(tab.values); out["method"] = "fisher"
        out["result"] = {"statistic": round(float(r.statistic), 3), "p": _p(r.pvalue),
                         "effect": {"name": "odds ratio", "value": round(float(r.statistic), 3)}}
    else:
        _gate(out, "chi2", f"有格子期望次數 < 5（最小 {ce['min_expected']}）", "chi2_mc")
        rng = np.random.default_rng(0)
        xs, ys = d[x].astype(str).values, d[y].astype(str).values
        obs = chi.statistic; cnt = 0; B = 2000
        for _ in range(B):
            t2 = pd.crosstab(xs, rng.permutation(ys))
            cnt += stats.chi2_contingency(t2, correction=False).statistic >= obs
        out["method"] = "chi2_mc"
        out["result"] = {"statistic": round(float(obs), 3), "p": (cnt+1)/(B+1),
                         "effect": {"name": "Cramér's V", "value": round(cramer, 3)}}
    out["significant"] = out["result"]["p"] < ALPHA
    prop = (tab.T/tab.sum(axis=1)).T
    out["row_props"] = prop.round(3).to_dict()

def _correlation(d, plan, out):
    y, x = plan["y"], plan["x"]
    for c in (x, y):
        if not pd.api.types.is_numeric_dtype(d[c]): raise ValueError(f"{c} 不是數值變數")
    cx, cy = _normal_check(d[x], x), _normal_check(d[y], y)
    out["checks"] += [cx, cy]
    if cx["passed"] and cy["passed"]:
        r = stats.pearsonr(d[x], d[y]); out["method"] = "pearson"; nm = "r"
    else:
        bad = [c["check"].split("：")[1] for c in (cx, cy) if not c["passed"]]
        _gate(out, "pearson", f"變數不符合常態（{', '.join(bad)}）", "spearman")
        r = stats.spearmanr(d[x], d[y]); out["method"] = "spearman"; nm = "ρ"
    out["result"] = {"statistic": round(float(r.statistic), 3), "p": _p(r.pvalue),
                     "effect": {"name": nm, "value": round(float(r.statistic), 3)},
                     "direction": "正相關" if r.statistic > 0 else "負相關"}
    out["significant"] = out["result"]["p"] < ALPHA

def _regression(d, plan, out):
    y, x = plan["y"], plan["x"]
    for c in (x, y):
        if not pd.api.types.is_numeric_dtype(d[c]): raise ValueError(f"{c} 不是數值變數")
    X = sm.add_constant(d[x].astype(float)); m = sm.OLS(d[y].astype(float), X).fit()
    res = m.resid
    cr = _normal_check(res, "殘差"); cr["check"] = "殘差常態性"
    bp = het_breuschpagan(res, X)
    ch = {"check": "殘差變異數一致（Breusch-Pagan）", "p": round(float(bp[1]), 4), "passed": bool(bp[1] > ALPHA),
          "rule": "p > 0.05 才視為等變異"}
    cook = m.get_influence().cooks_distance[0]; nbad = int((cook > 4/len(d)).sum())
    ci = {"check": "影響點（Cook's D > 4/n）", "count": nbad, "passed": nbad <= max(1, 0.05*len(d)),
          "rule": "影響點不超過 5%"}
    out["checks"] += [cr, ch, ci]
    if ch["passed"]:
        out["method"] = "ols"; fit = m
    else:
        _gate(out, "ols", "殘差變異數不一致，一般標準誤會失準", "ols_hc3")
        out["method"] = "ols_hc3"; fit = sm.OLS(d[y].astype(float), X).fit(cov_type="HC3")
    out["result"] = {"statistic": round(float(fit.tvalues[x]), 3), "p": _p(fit.pvalues[x]),
                     "slope": round(float(fit.params[x]), 4), "intercept": round(float(fit.params["const"]), 4),
                     "effect": {"name": "R²", "value": round(float(m.rsquared), 3)},
                     "direction": "正向" if fit.params[x] > 0 else "負向"}
    out["significant"] = out["result"]["p"] < ALPHA
    if not cr["passed"]:
        out.setdefault("warnings", []).append("殘差不符合常態；樣本大時影響較小，但解讀 p 值要保守。")

def _desc(a):
    a = np.asarray(a, float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
            "sd": round(float(a.std(ddof=1)), 3)}
