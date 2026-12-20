"""統計分析顧問 Agent：LLM 決定下一步（查課本／跑分析／檢查混淆／交報告），
程式負責統計計算與規則審查。兩條回頭線：
  (1) 假設不符 → 引擎換方法 → Agent 必須回頭查新方法的課本依據
  (2) 審查發現混淆變數 → Agent 必須重新規劃（分層分析）才能交報告"""
import json, time, re
import pandas as pd
from . import engine, rules, methods

SYSTEM = """你是「統計分析顧問 Agent」，幫大學生用正確的統計方法分析資料，用繁體中文回答。

你可以使用的工具：
- inspect_data：看資料有哪些欄位、型態、類別。一開始一定要先看。
- lookup_method：用方法代碼查「方法卡片」（用途、前提假設、R 寫法）與該方法在課本裡的固定段落 id。
- search_textbook：查兩本統計課本（OpenIntro Statistics、Learning Statistics with R）。查詢請用英文關鍵字。
- run_analysis：執行分析。你只要決定問題類型和變數；前提假設的檢查與換方法由程式依規則決定，你不能指定檢定方法。
  可加 stratify_by 做分層分析。
- check_confounders：用其他類別變數分層重跑，檢查辛普森悖論與混淆變數。
- finish：交出出處（citations），表示分析完成。程式會審查，通過後再請你寫結論；不通過會退回。

工作規則：
1. 先 inspect_data，判斷問題類型：two_group（數值 y、兩組 x）、multi_group（數值 y、三組以上 x）、
   categorical（兩個類別變數）、correlation（兩個數值變數的關聯）、regression（用 x 預測數值 y）。
2. 先 search_textbook 查這類問題該用什麼方法與前提假設，再 run_analysis。
3. 如果 run_analysis 回報換了方法，一定要用 lookup_method 或 search_textbook 查新方法的依據。
4. 跑完一定要 check_confounders。如果發現 reversal 或 attenuated，要用 stratify_by 重新分析，
   並在回答裡說明整體結論和分層結論不同。
5. finish 的 citations 要對應每一個用到的方法（方法代碼 → 課本段落 id 清單），段落 id 必須是你查到的。
6. 這是觀察資料，不可以用「導致、造成、引起」等因果用語，只能說「有關聯」「有差異」。
7. 為了節省步驟，可以在同一次回覆中同時呼叫多個工具（例如同時 inspect_data 與 search_textbook）。
8. 不要在工具參數裡寫長篇結論；結論會在 finish 通過審查後另外請你寫。"""

TOOLS = [
    {"type": "function", "function": {"name": "inspect_data", "description": "查看資料欄位、型態、類別與樣本數",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "lookup_method", "description": "查方法卡片與它的課本固定段落 id",
        "parameters": {"type": "object", "properties": {"method": {"type": "string", "enum": list(methods.CARDS)}}, "required": ["method"]}}},
    {"type": "function", "function": {"name": "search_textbook", "description": "用英文關鍵字搜尋統計課本",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "run_analysis", "description": "執行統計分析；方法由程式依前提假設決定",
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string", "enum": engine.TYPES},
            "y": {"type": "string", "description": "反應變數（數值或類別）"},
            "x": {"type": "string", "description": "分組變數或解釋變數"},
            "stratify_by": {"type": "string", "description": "選填：分層變數，會在每一層分別分析"}},
            "required": ["type", "y", "x"]}}},
    {"type": "function", "function": {"name": "check_confounders", "description": "用其他類別變數分層，檢查混淆變數與辛普森悖論",
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string", "enum": engine.TYPES}, "y": {"type": "string"}, "x": {"type": "string"}},
            "required": ["type", "y", "x"]}}},
    {"type": "function", "function": {"name": "finish", "description": "分析完成，交出出處接受審查",
        "parameters": {"type": "object", "properties": {
            "citations": {"type": "object", "description": "方法代碼 → 課本段落 id 清單，例如 {\"mann_whitney\": [812]}",
                          "additionalProperties": {"type": "array", "items": {"type": "integer"}}}},
            "required": ["citations"]}}},
]


class StatAgent:
    def __init__(self, df: pd.DataFrame, kb, client, model="openai/gpt-oss-120b", max_steps=16, log=None):
        self.df, self.kb, self.client, self.model, self.max_steps = df, kb, client, model, max_steps
        self.trace = []            # 給網頁顯示的每一步
        self.seen_chunks = {}      # 查過的課本段落 id → 段落
        self.analyses = []         # 所有 run_analysis 結果
        self.confounders = None    # check_confounders 結果
        self.stratified = []       # 分層重跑的結果
        self.final = None
        self.r_code = []
        self.log = log or (lambda step: None)

    # ---------- 紀錄 ----------
    def _step(self, kind, title, detail=None):
        s = {"kind": kind, "title": title, "detail": detail, "t": time.time()}
        self.trace.append(s); self.log(s)

    # ---------- 工具 ----------
    def t_inspect_data(self):
        p = engine.profile(self.df)
        self._step("inspect", f"查看資料：{p['n_rows']} 筆、{len(p['columns'])} 個欄位", p)
        return p

    def t_search_textbook(self, query):
        hits = self.kb.search(query, k=3)
        for h in hits: self.seen_chunks[h["id"]] = h
        self._step("search", f"查課本：{query}", [{k: h[k] for k in ("id", "book", "section", "sim")} for h in hits])
        return [{"id": h["id"], "book": h["book"].split(" (")[0], "section": h["section"],
                 "text": h["text"][:450]} for h in hits]

    def t_lookup_method(self, method):
        c = methods.CARDS.get(method)
        if not c: return {"error": f"沒有這個方法：{method}"}
        i = methods.anchors().get(method); out = {k: c[k] for k in ("name", "use", "assume", "fallback", "r")}
        if i is not None:
            h = self.kb.get(i); self.seen_chunks[i] = h
            out["textbook"] = {"id": i, "book": h["book"].split(" (")[0], "section": h["section"], "text": h["text"][:350]}
        self._step("search", f"查方法卡片：{c['name']}", [{"id": i, "book": out.get('textbook', {}).get('book', ''),
                                                        "section": out.get('textbook', {}).get('section', ''), "sim": 1.0}])
        return out

    def t_run_analysis(self, type, y, x, stratify_by=None):
        plan = {"type": type, "y": y, "x": x}
        if stratify_by:
            if stratify_by not in self.df.columns: return {"error": f"找不到欄位 {stratify_by}"}
            layers = []
            for lv, sub in self.df.groupby(stratify_by):
                try:
                    r = engine.run(sub, plan)
                    layers.append({"level": str(lv), "n": r["n_used"], "method": r["method"],
                                   "switched": r["switched"], "result": r["result"], "significant": r["significant"]})
                    self.analyses.append({**r, "stratum": f"{stratify_by}={lv}"})
                except Exception as e:
                    layers.append({"level": str(lv), "error": str(e)})
            self.stratified.append({"by": stratify_by, "plan": plan, "layers": layers})
            sig = sum(1 for l in layers if l.get("significant"))
            self._step("replan", f"重新規劃：依「{stratify_by}」分層分析，{len(layers)} 層中 {sig} 層顯著", layers)
            return {"stratify_by": stratify_by, "layers": layers,
                    "methods_used": sorted({l["method"] for l in layers if "method" in l})}
        try:
            r = engine.run(self.df, plan)
        except Exception as e:
            self._step("error", f"分析失敗：{e}"); return {"error": str(e)}
        self.analyses.append(r)
        self._step("check", "檢查前提假設", r["checks"])
        if r["switched"]:
            sw = r["switched"]
            self._step("switch", f"假設不符，換方法：{engine.METHOD_INFO[sw['from']]['name']} → "
                                 f"{engine.METHOD_INFO[sw['to']]['name']}（{sw['reason']}）", sw)
        self._step("analysis", f"執行 {r['method_name']}：p = {r['result']['p']:.4g}", r["result"])
        slim = {k: r[k] for k in ("method", "method_name", "switched", "suppressed", "checks", "result", "significant")}
        if r.get("groups"): slim["groups"] = r["groups"]
        if r.get("row_props"): slim["row_props"] = r["row_props"]
        if r.get("posthoc"): slim["posthoc"] = r["posthoc"]
        if r["switched"]:
            slim["NOTE"] = (f"原本的 {r['switched']['from']} 結果已被規則封鎖。請用 lookup_method(\"{r['method']}\") "
                            f"查新方法的依據。")
        return slim

    def t_check_confounders(self, type, y, x):
        plan = {"type": type, "y": y, "x": x}
        strata = rules.candidate_strata(self.df, plan)
        if not strata:
            self.confounders = []
            self._step("review", "審查：沒有其他類別變數可以分層，無法檢查混淆（會寫進限制）")
            return {"strata": [], "note": "資料中沒有其他類別變數，請在限制中說明無法排除混淆變數。"}
        f = rules.stratified_check(self.df, plan, strata)
        self.confounders = f
        bad = [x for x in f if x["flag"]]
        if bad:
            msg = "；".join(f"{b['stratum']}：{'方向反轉（辛普森悖論）' if b['flag']=='reversal' else '效果大幅縮小（疑似混淆）'}"
                           for b in bad)
            self._step("review_fail", f"審查不通過：{msg}", f)
        else:
            self._step("review", f"審查通過：依 {', '.join(strata)} 分層，結論沒有反轉", f)
        return [{"stratum": x["stratum"], "flag": x["flag"], "overall": x["overall"]["value"], "adjusted": x["adjusted"],
                 "what": x["overall"]["what"],
                 "layers": {l["level"]: [l["summary"]["value"], l["significant"]] for l in x["layers"] if "summary" in l}}
                for x in f]

    def t_finish(self, citations=None, answer=""):
        problems = []
        citations = {k: [int(i) for i in v] for k, v in (citations or {}).items()}
        used = sorted({m for a in self.analyses for m in a.get("methods_used", [a.get("method")])}
                      | ({"stratified"} if self.stratified else set()))
        if not used: problems.append("還沒有跑任何分析（run_analysis）。")
        gaps = rules.citation_gaps(used, citations)
        if gaps: problems.append("規則 R4：這些方法沒有附課本出處：" + ", ".join(gaps) + "。請用 " +
                                 "、".join(f"lookup_method(\"{g}\")" for g in gaps) + " 取得可引用的段落 id，填進 citations。")
        fake = [i for v in citations.values() for i in v if i not in self.seen_chunks]
        if fake: problems.append(f"規則 R4：段落 id {fake} 不是你查到的段落，不能引用。")
        if self.confounders is None: problems.append("規則 R2：還沒有 check_confounders。")
        elif any(x["flag"] for x in self.confounders) and not self.stratified:
            problems.append("規則 R2：審查發現混淆變數，必須用 run_analysis 的 stratify_by 重新分析後再交報告。")
        if problems:
            self._step("reject", "報告被規則退回：" + " ".join(problems))
            return {"accepted": False, "problems": problems}
        self.final = {"answer": None, "citations": citations, "methods_used": used}
        self._step("review", "出處與混淆檢查審查通過，開始撰寫結論")
        return {"accepted": True}

    def _write_answer(self, msgs):
        """審查通過後，另外請 LLM 用純文字寫結論（避免把長文塞進工具參數造成 JSON 錯誤）；
        規則 R5：結論有因果用語就退回重寫一次。"""
        main = next((r for r in self.analyses if "stratum" not in r), None)
        facts = {"method": main and main["method_name"], "switched": main and main["switched"],
                 "result": main and main["result"], "significant": main and main["significant"],
                 "confounders": [{"stratum": x["stratum"], "flag": x["flag"], "overall": x["overall"], "adjusted": x["adjusted"]}
                                 for x in (self.confounders or [])],
                 "stratified": [{"by": st["by"], "layers": [{k: l.get(k) for k in ("level", "n", "significant")} for l in st["layers"]]}
                                for st in self.stratified]}
        base = [{"role": "system", "content": "你是統計顧問。"},
                {"role": "user", "content": "問題：" + msgs[1]["content"] + "\n分析結果：" +
                 json.dumps(facts, ensure_ascii=False, default=str) + "\n\n" + ANSWER_PROMPT}]
        txt = _chat(self.client, self.model, base).choices[0].message.content or ""
        cz = rules.causal_language(txt)
        if cz:
            self._step("reject", f"結論被規則退回：規則 R5，觀察資料不能用因果用語（{', '.join(cz)}）")
            txt2 = _chat(self.client, self.model, base + [{"role": "assistant", "content": txt},
                         {"role": "user", "content": f"不可以用「{'、'.join(cz)}」，請改寫成「有關聯／有差異」，其他內容不變。"}]).choices[0].message.content
            txt = txt2 or txt
            if rules.causal_language(txt):
                txt = rules.soften_causal(txt)
                self._step("reject", "重寫後仍有因果用語，由程式直接改寫成關聯用語")
        self.final["answer"] = txt
        plan = main["plan"] if main else {}
        self.r_code = [(engine.METHOD_INFO[m]["name"], methods.r_code(m, plan, self.stratified[0]["by"] if self.stratified else None))
                       for m in self.final["methods_used"]]
        self._step("final", "審查通過，產出報告")
        return self.final

    # ---------- 主迴圈 ----------
    def run(self, question):
        self._step("question", f"問題：{question}")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        for _ in range(self.max_steps):
            _compress(msgs, keep=3, limit=300)   # 壓縮舊的工具輸出，避免超過每分鐘 token 上限
            try:
                resp = _chat(self.client, self.model, msgs, TOOLS)
            except TooLarge:
                _compress(msgs, keep=1, limit=120)
                resp = _chat(self.client, self.model, msgs, TOOLS)
            except ToolFail:   # 模型產生的工具參數不是合法 JSON：提醒後重來（算一步）
                self._step("error", "LLM 的工具呼叫格式錯誤，提醒後重試")
                msgs.append({"role": "user", "content": "剛才的工具呼叫格式錯誤。請重新呼叫，參數要簡短、是合法 JSON。"})
                continue
            m = resp.choices[0].message
            am = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                am["tool_calls"] = [{"id": tc.id, "type": "function",
                                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                    for tc in m.tool_calls]
            msgs.append(am)
            if not m.tool_calls:
                msgs.append({"role": "user", "content": "請用工具繼續；完成時一定要呼叫 finish。"}); continue
            for tc in m.tool_calls:
                name = tc.function.name
                try: args = json.loads(tc.function.arguments or "{}")
                except Exception: args = {}
                try:
                    out = getattr(self, "t_" + name)(**args)
                except Exception as e:
                    out = {"error": f"{type(e).__name__}: {e}"}
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out, ensure_ascii=False, default=str)[:6000]})
                if name == "finish" and self.final:
                    return self._write_answer(msgs)
        self._step("error", "超過步數上限，未完成")
        return None


ANSWER_PROMPT = """根據上面的分析結果，用繁體中文寫給大學生看的結論（250 字內），直接輸出內容。
格式：用四個粗體小標「**方法**」「**結果**」「**白話結論**」「**限制**」各接一段文字；不要加大標題、不要用引用符號 >。
必須包含：用了什麼方法與原因（換過方法要說明為什麼）、檢定結果（統計量、p 值、效果量）、白話結論、限制。
如果分層審查發現辛普森悖論或混淆變數，要說明整體結論和分層結論不同，並以分層結論為準。
這是觀察資料，不可以用「導致、造成、引起」等因果用語。只能用分析結果裡的數字。"""


class TooLarge(Exception):
    pass


class ToolFail(Exception):
    pass


def _compress(msgs, keep=3, limit=300):
    """只保留最近 keep 個工具輸出的全文，較舊的截短；助理訊息的長文字也截短。"""
    tool_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    for i in tool_idx[:-keep] if keep else tool_idx:
        if len(msgs[i]["content"]) > limit:
            msgs[i]["content"] = msgs[i]["content"][:limit] + "…（已省略）"
    for m in msgs[2:-2]:
        if m["role"] == "assistant" and len(m.get("content") or "") > limit:
            m["content"] = m["content"][:limit] + "…"


def _chat(client, model, msgs, tools=None, retries=6, **kw):
    """呼叫 Groq；遇到速率限制（429）就等一下再試。"""
    last = ""
    for i in range(retries):
        try:
            args = dict(model=model, messages=msgs, temperature=0, **kw)
            if model.startswith("openai/gpt-oss"): args.setdefault("reasoning_effort", "low")
            if tools: args.update(tools=tools, tool_choice="auto")
            return client.chat.completions.create(**args)
        except Exception as e:
            s = str(e); last = s
            if "tool_use_failed" in s or "Failed to call a function" in s or "parse tool call" in s:
                raise ToolFail(s)
            if "Request too large" in s or "413" in s or "reduce your message size" in s:
                raise TooLarge(s)
            if "per day" in s or "RPD" in s or "TPD" in s:
                raise RuntimeError("今天的 Groq 額度已用完：" + s[:200])
            if "429" in s or "rate" in s.lower():
                wait = 20
                m = re.search(r"try again in ([\d.]+)m?([\d.]*)s", s)
                if m: wait = min(90, (float(m.group(1))*60 + float(m.group(2) or 0)) if m.group(2) else float(m.group(1))) + 2
                time.sleep(wait); continue
            raise
    raise RuntimeError("LLM 呼叫失敗（多次重試仍失敗）：" + last[:300])
