"""網頁版流程（省額度）：LLM 只做兩件事——把問題轉成分析計畫、把結果寫成白話；
查課本、檢查假設、換方法、審查混淆、出處都由程式依規則完成。
LLM 額度用完或失敗時，自動切換成「手動模式」，網頁照常運作。"""
import json, re, time
import pandas as pd
from . import engine, rules, methods
from .agent import _chat

PLAN_PROMPT = """你是統計顧問。根據資料欄位和使用者的問題，決定分析計畫，只輸出 JSON：
{{"type": "two_group|multi_group|categorical|correlation|regression|out_of_scope",
 "y": "反應變數欄位名", "x": "分組／解釋變數欄位名", "reason": "一句話說明"}}
規則：two_group = 數值 y 比較兩組 x；multi_group = 數值 y 比較三組以上 x；categorical = 兩個類別變數的關聯；
correlation = 兩個數值變數的關聯；regression = 用數值 x 預測數值 y。不屬於這五種就回 out_of_scope。
欄位名必須完全照抄下面的資料欄位。
資料欄位：{cols}"""

EXPLAIN_PROMPT = """你是統計顧問，請用繁體中文、給大學生看的語氣，寫一段分析結論（250 字內）。
格式：用四個粗體小標「**方法**」「**結果**」「**白話結論**」「**限制**」各接一段文字；不要加大標題、不要用引用符號 >。
必須包含：用了什麼方法與原因（如果換過方法要說明為什麼）、檢定結果（統計量、p 值、效果量）、白話結論、限制。
如果分層審查發現辛普森悖論或混淆變數，一定要說明整體結論和分層結論不同，並以分層結論為準。
這是觀察資料，不可以用「導致、造成、引起」等因果用語。只根據下面的分析結果寫，不要自己編數字。"""


class WebPipeline:
    def __init__(self, df, kb, client=None, models=("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"), log=None):
        self.df, self.kb, self.client, self.models = df, kb, client, list(models)
        self.trace, self.seen_chunks, self.analyses, self.stratified = [], {}, [], []
        self.confounders, self.final, self.llm_used, self.r_code = None, None, None, []
        self.log = log or (lambda s: None)

    def _step(self, kind, title, detail=None):
        s = {"kind": kind, "title": title, "detail": detail, "t": time.time()}
        self.trace.append(s); self.log(s)

    def _llm(self, msgs, json_mode=False):
        if not self.client: return None
        for m in self.models:
            try:
                kw = {"response_format": {"type": "json_object"}} if json_mode else {}
                r = _chat(self.client, m, msgs, retries=2, **kw)
                txt = r.choices[0].message.content or ""
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
                self.llm_used = m
                return txt
            except Exception as e:
                self._step("error", f"{m} 無法使用（{str(e)[:60]}…），改用下一個模型")
        return None

    # ---------- 1. 理解問題 ----------
    def plan(self, question):
        prof = engine.profile(self.df)
        cols = [{k: c[k] for k in ("name", "type") if k in c} | ({"levels": c["levels"][:6]} if "levels" in c else {})
                for c in prof["columns"]]
        txt = self._llm([{"role": "system", "content": PLAN_PROMPT.format(cols=json.dumps(cols, ensure_ascii=False))},
                         {"role": "user", "content": question}], json_mode=True)
        if txt is None: return None
        try:
            p = json.loads(txt)
        except Exception:
            return None
        return p

    # ---------- 2～5. 程式依規則執行 ----------
    def _cite(self, method):
        i = methods.anchors().get(method)
        if i is not None:
            h = self.kb.get(i) if hasattr(self.kb, "get") else None
            if h: self.seen_chunks[i] = h
            return [i]
        return []

    def run(self, question, manual_plan=None):
        self._step("question", f"問題：{question}")
        p = engine.profile(self.df)
        self._step("inspect", f"查看資料：{p['n_rows']} 筆、{len(p['columns'])} 個欄位", p)
        plan = manual_plan
        if plan is None:
            plan = self.plan(question)
            if plan is None:
                self._step("error", "LLM 目前無法使用（可能額度用完），請改用下方的「手動設定」選擇分析類型與變數")
                return None
            self._step("plan", f"理解問題（{self.llm_used}）：{plan.get('type')}，y = {plan.get('y')}，x = {plan.get('x')}。"
                               f"{plan.get('reason', '')}", plan)
        else:
            self._step("plan", f"手動設定：{plan['type']}，y = {plan['y']}，x = {plan['x']}", plan)
        if plan.get("type") == "out_of_scope":
            self._step("error", "這個問題不屬於目前支援的五種分析（兩組比較、多組比較、類別關聯、相關、迴歸），所以不硬套方法。")
            return None
        plan = {k: plan.get(k) for k in ("type", "y", "x")}
        # 查課本：這類問題的方法與前提假設（混合搜尋）
        q0 = engine.METHOD_INFO[{"two_group": "student_t", "multi_group": "anova", "categorical": "chi2",
                                 "correlation": "pearson", "regression": "ols"}.get(plan["type"], "student_t")]["query"]
        hits = self.kb.search(q0, k=3)
        for h in hits: self.seen_chunks[h["id"]] = h
        self._step("search", f"查課本：{q0}", [{k: h[k] for k in ("id", "book", "section", "sim")} for h in hits])
        try:
            r = engine.run(self.df, plan)
        except Exception as e:
            self._step("error", f"分析失敗：{e}"); return None
        self.analyses.append(r)
        self._step("check", "檢查前提假設", r["checks"])
        if r["switched"]:
            sw = r["switched"]
            self._step("switch", f"假設不符，換方法：{engine.METHOD_INFO[sw['from']]['name']} → "
                                 f"{engine.METHOD_INFO[sw['to']]['name']}（{sw['reason']}）", sw)
            hits = self.kb.search(engine.METHOD_INFO[r["method"]]["query"], k=3)
            for h in hits: self.seen_chunks[h["id"]] = h
            self._step("search", f"回頭查新方法的依據：{engine.METHOD_INFO[r['method']]['query']}",
                       [{k: h[k] for k in ("id", "book", "section", "sim")} for h in hits])
        self._step("analysis", f"執行 {r['method_name']}：p = {r['result']['p']:.4g}", r["result"])
        # 審查：混淆變數
        strata = rules.candidate_strata(self.df, plan)
        self.confounders = rules.stratified_check(self.df, plan, strata) if strata else []
        bad = [x for x in self.confounders if x["flag"]]
        if not strata:
            self._step("review", "審查：沒有其他類別變數可以分層，無法排除混淆（寫進限制）")
        elif bad:
            b = bad[0]
            self._step("review_fail", f"審查不通過：依「{b['stratum']}」分層後"
                                      f"{'方向反轉（辛普森悖論）' if b['flag']=='reversal' else '效果大幅縮小（疑似混淆）'}", self.confounders)
            layers = []
            for lv, sub in self.df.groupby(b["stratum"]):
                try:
                    rr = engine.run(sub, plan); self.analyses.append({**rr, "stratum": f"{b['stratum']}={lv}"})
                    layers.append({"level": str(lv), "n": rr["n_used"], "method": rr["method"], "result": rr["result"],
                                   "significant": rr["significant"]})
                except Exception as e:
                    layers.append({"level": str(lv), "error": str(e)})
            self.stratified.append({"by": b["stratum"], "plan": plan, "layers": layers})
            self._step("replan", f"重新規劃：依「{b['stratum']}」分層分析，{len(layers)} 層中 "
                                 f"{sum(1 for l in layers if l.get('significant'))} 層顯著", layers)
        else:
            self._step("review", f"審查通過：依 {', '.join(strata)} 分層，結論沒有反轉")
        # 出處（規則 R4）：每個用到的方法都附上方法卡片的固定段落
        used = sorted({m for a in self.analyses for m in a.get("methods_used", [a["method"]])} |
                      ({"stratified"} if self.stratified else set()))
        cites = {m: self._cite(m) for m in used}
        self.r_code = [(engine.METHOD_INFO[m]["name"], methods.r_code(m, plan, self.stratified[0]["by"] if self.stratified else None))
                       for m in used]
        # 6. 白話結論
        summary = {"question": question, "method": r["method_name"], "switched": r["switched"], "checks": r["checks"],
                   "result": r["result"], "groups": r.get("groups"), "row_props": r.get("row_props"),
                   "posthoc": r.get("posthoc"),
                   "confounders": [{"stratum": x["stratum"], "flag": x["flag"], "overall": x["overall"], "adjusted": x["adjusted"]}
                                   for x in self.confounders],
                   "stratified": [{"by": s["by"], "layers": [{k: l.get(k) for k in ("level", "n", "result", "significant")}
                                                           for l in s["layers"]]} for s in self.stratified]}
        txt = self._llm([{"role": "system", "content": EXPLAIN_PROMPT},
                         {"role": "user", "content": json.dumps(summary, ensure_ascii=False, default=str)}])
        if txt:
            cz = rules.causal_language(txt)
            if cz:   # 規則 R5：因果用語 → 退回重寫一次
                self._step("reject", f"結論被規則退回：觀察資料不能用因果用語（{', '.join(cz)}）")
                txt2 = self._llm([{"role": "system", "content": EXPLAIN_PROMPT},
                                  {"role": "user", "content": json.dumps(summary, ensure_ascii=False, default=str)},
                                  {"role": "assistant", "content": txt},
                                  {"role": "user", "content": f"不可以用「{'、'.join(cz)}」，請改寫成「有關聯／有差異」。"}])
                txt = txt2 or txt
                if rules.causal_language(txt):
                    txt = rules.soften_causal(txt)
                    self._step("reject", "重寫後仍有因果用語，由程式直接改寫成關聯用語")
            self._step("final", f"產出報告（白話結論由 {self.llm_used} 撰寫）")
        else:
            txt = "（LLM 目前無法使用，以下為程式產生的結果摘要）\n\n" + _auto_summary(r, self.confounders)
            self._step("final", "產出報告（手動模式：未使用 LLM）")
        self.final = {"answer": txt, "citations": cites, "methods_used": used}
        return self.final


def _auto_summary(r, conf):
    res = r["result"]; eff = res.get("effect") or {}
    s = f"- 方法：**{r['method_name']}**"
    if r["switched"]: s += f"（{r['switched']['reason']}，所以不用 {engine.METHOD_INFO[r['switched']['from']]['name']}）"
    s += f"\n- 統計量 = {res['statistic']}，p = {res['p']:.4g}，{eff.get('name', '效果量')} = {eff.get('value', '—')}"
    s += f"\n- 在 α = 0.05 下{'有' if r['significant'] else '沒有'}顯著差異／關聯"
    bad = [x for x in (conf or []) if x["flag"]]
    if bad: s += f"\n- ⚠️ 依「{bad[0]['stratum']}」分層後結論改變，請以分層結果為準"
    return s
