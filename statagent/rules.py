"""規則審查：寫死在程式裡的檢查，LLM 無法跳過。
R1 前提假設閘門（在 engine.py：假設沒過，原方法結果不准輸出）
R2 混淆變數／辛普森悖論：用其他類別變數分層重跑，看結論會不會反轉
R3 多重比較：同一次分析跑了 k 個檢定，就要做 Bonferroni 校正
R4 出處：用到的每一個方法，都必須附上課本段落
R5 因果用語：觀察資料不能寫「導致、造成、使得」"""
import re, numpy as np, pandas as pd
from . import engine

def candidate_strata(df, plan, max_levels=8):
    used = {plan.get("x"), plan.get("y")}
    out = []
    for c in df.columns:
        if c in used: continue
        s = df[c]
        nl = s.nunique()
        if 2 <= nl <= max_levels and not (pd.api.types.is_float_dtype(s) and nl > 7):
            out.append(c)
    return out

def _effect_sign(res):
    t = res["type"]; r = res["result"]
    if t in ("correlation", "regression"): return np.sign(r.get("slope", r["statistic"]))
    return None

def stratified_check(df, plan, strata):
    """R2：對每個分層變數，在每一層裡重跑同樣的分析，比較方向與顯著性。"""
    overall = engine.run(df, plan)
    findings = []
    for s in strata:
        layers = []
        for lv, sub in df.groupby(s):
            try:
                r = engine.run(sub, plan)
                layers.append({"level": str(lv), "n": r["n_used"], "method": r["method"], "p": r["result"]["p"],
                               "significant": r["significant"], "summary": _summ(sub, plan, r)})
            except Exception as e:
                layers.append({"level": str(lv), "error": str(e)})
        ok = [l for l in layers if "error" not in l]
        if len(ok) < 2: continue
        flag = None; osum = _summ(df, plan, overall)
        # 調整後效果：各層效果以樣本數加權平均（概念同 Mantel-Haenszel）
        w = np.array([l["n"] for l in ok], float); v = np.array([l["summary"]["value"] for l in ok], float)
        adj = float((w*v).sum()/w.sum()); ov = float(osum["value"])
        if ov != 0 and np.sign(adj) != np.sign(ov) and abs(adj) > 0.1*abs(ov):
            flag = "reversal"            # 分層後方向反轉 → 辛普森悖論
        elif overall["significant"] and abs(adj) < 0.5*abs(ov):
            flag = "attenuated"          # 分層後效果大幅縮小 → 疑似混淆變數
        findings.append({"stratum": s, "overall": osum, "adjusted": round(adj, 3), "overall_p": overall["result"]["p"],
                         "layers": layers, "flag": flag})
    return findings

def _summ(sub, plan, r):
    t = plan["type"]; y, x = plan["y"], plan["x"]
    if t in ("correlation",): return {"what": "相關係數", "value": r["result"]["statistic"]}
    if t == "regression": return {"what": "斜率", "value": r["result"]["slope"]}
    if t == "categorical":
        tab = pd.crosstab(sub[x].astype(str), sub[y].astype(str))
        rows, cols = sorted(tab.index), sorted(tab.columns)
        p = (tab.T/tab.sum(axis=1)).T
        v = float(p.loc[rows[0], cols[0]] - p.loc[rows[1], cols[0]]) if len(rows) >= 2 else 0.0
        return {"what": f"「{x}={rows[0]}」減「{x}={rows[1]}」的「{y}={cols[0]}」比例差", "value": round(v, 3)}
    g = sorted(sub[x].astype(str).unique())
    if len(g) >= 2:
        a = sub[sub[x].astype(str) == g[0]][y].median(); b = sub[sub[x].astype(str) == g[1]][y].median()
        return {"what": f"{g[0]} 減 {g[1]} 的中位數差", "value": round(float(a-b), 3)}
    return {"what": "", "value": 0.0}

def bonferroni(pvals):
    k = len(pvals)
    return [{"p_raw": p, "p_bonf": min(1.0, p*k), "significant": p*k < engine.ALPHA} for p in pvals]

CAUSAL = ["導致", "造成", "使得", "引起", "所致", "cause", "causes", "caused", "leads to"]
def causal_language(text):
    return [w for w in CAUSAL if re.search(w, text, flags=re.I)]

def citation_gaps(methods_used, citations):
    """R4：每個用到的方法，都要有至少一段課本出處。citations: {method: [chunk ids]}"""
    return [m for m in methods_used if not citations.get(m)]


def soften_causal(text):
    """LLM 重寫後仍有因果用語時，由程式直接改寫成關聯用語（最後一道保險）。"""
    text = re.sub(r"由([^，。；、]{1,15}?)(造成|導致|引起|所致)", r"與\1有關", text)
    text = re.sub(r"(導致|造成|引起)", "與…有關聯的", text)
    return text.replace("所致", "有關")
