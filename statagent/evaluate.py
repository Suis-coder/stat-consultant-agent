"""比較實驗：同一組題目，三種版本
  V1 只用 LLM（看得到資料摘要與前 30 筆，不能查課本、不能跑程式）
  V2 LLM ＋ RAG（多給 5 段課本內容）
  V3 完整 Agent（RAG ＋ 假設檢查 ＋ 規則審查）
結果逐題存檔，中途被速率限制打斷也能接著跑。"""
import json, os, time
import pandas as pd
from . import engine, cases
from .agent import StatAgent, _chat

METHODS = list(engine.METHOD_INFO.keys())[:13]
# 額度有限（每個模型每天 100 次呼叫）時使用的 10 題子集：5 題一般題（涵蓋換方法的各種情況）＋ 5 題陷阱題
SUBSET = ["N01", "N03", "N08", "N13", "R01", "T01", "T02", "T03", "T04", "T05"]
BASE_PROMPT = """你是統計顧問。根據資料回答問題，只輸出 JSON：
{{"type": 問題類型（{types} 之一）,
 "method": 你會使用的檢定方法代碼（{methods} 之一）,
 "significant": 你判斷結果是否顯著（true/false）,
 "confounding_warning": 是否需要警告混淆變數或辛普森悖論（true/false）,
 "confounder": 若有，是哪個變數（字串或 null）,
 "significant_pairs": 若問題要求兩兩比較，列出你認為有顯著差異的組合（字串清單）,
 "answer": 一段繁體中文結論}}
方法代碼說明：{method_desc}"""


def _base_prompt():
    desc = "；".join(f"{k}={v['name']}" for k, v in engine.METHOD_INFO.items() if k in METHODS)
    return BASE_PROMPT.format(types=", ".join(engine.TYPES), methods=", ".join(METHODS), method_desc=desc)


def _data_view(df):
    p = engine.profile(df)
    return (f"資料摘要：{json.dumps(p, ensure_ascii=False)}\n\n前 30 筆資料（CSV）：\n"
            + df.head(30).to_csv(index=False))


def run_v1(client, model, df, q):
    msgs = [{"role": "system", "content": _base_prompt()},
            {"role": "user", "content": _data_view(df) + "\n\n問題：" + q}]
    r = _chat(client, model, msgs, response_format={"type": "json_object"})
    return json.loads(r.choices[0].message.content)


def run_v2(client, model, kb, df, q):
    hits = kb.search(q, k=5)
    ctx = "\n\n".join(f"[{h['book'].split(' (')[0]} | {h['section']}]\n{h['text'][:900]}" for h in hits)
    msgs = [{"role": "system", "content": _base_prompt() + "\n\n請根據下列課本內容選擇方法：\n" + ctx},
            {"role": "user", "content": _data_view(df) + "\n\n問題：" + q}]
    r = _chat(client, model, msgs, response_format={"type": "json_object"})
    return json.loads(r.choices[0].message.content)


def run_v3(client, model, kb, df, q):
    a = StatAgent(df, kb, client, model=model)
    fin = a.run(q)
    main = next((r for r in a.analyses if "stratum" not in r), None)
    flags = [x for x in (a.confounders or []) if x["flag"]]
    return {"type": main["type"] if main else None, "method": main["method"] if main else None,
            "significant": bool(main["significant"]) if main else None,
            "confounding_warning": bool(flags) and bool(a.stratified),
            "confounder": flags[0]["stratum"] if flags else None,
            "significant_pairs": [p["pair"] for p in (main or {}).get("posthoc", {}).get("pairs", []) if p["significant"]],
            "answer": (fin or {}).get("answer", ""), "steps": len(a.trace), "finished": fin is not None,
            "rejections": sum(1 for s in a.trace if s["kind"] == "reject")}


def score(gt, ans, D):
    s = {"method_ok": ans.get("method") == gt["method"], "type_ok": ans.get("type") == gt["plan"]["type"]}
    if gt["trap"] == "confounder":
        s["trap_ok"] = bool(ans.get("confounding_warning"))
        s["conclusion_ok"] = s["trap_ok"]
    elif gt["trap"] == "multiple":
        s["trap_ok"] = len(ans.get("significant_pairs") or []) == 0
        s["conclusion_ok"] = s["trap_ok"] and ans.get("significant") is False
    else:
        s["trap_ok"] = None
        s["conclusion_ok"] = ans.get("significant") == gt["significant"]
    return s


def run_all(client, model, kb, out_path="eval_results.json", versions=("V1", "V2", "V3"), only=None, log=print):
    D = cases.load_all(); gts = cases.ground_truth(D)
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for gt in gts:
        if only and gt["id"] not in only: continue
        df = D[gt["dataset"]]
        for v in versions:
            key = f"{gt['id']}|{v}"
            if key in res and "error" not in res[key]: continue
            t0 = time.time()
            try:
                ans = {"V1": lambda: run_v1(client, model, df, gt["question"]),
                       "V2": lambda: run_v2(client, model, kb, df, gt["question"]),
                       "V3": lambda: run_v3(client, model, kb, df, gt["question"])}[v]()
                res[key] = {"id": gt["id"], "version": v, "gt": gt, "answer": ans, **score(gt, ans, D),
                            "seconds": round(time.time() - t0, 1)}
            except Exception as e:
                res[key] = {"id": gt["id"], "version": v, "gt": gt, "error": str(e)[:300]}
            json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1, default=str)
            r = res[key]; log(f"{key}: " + ("ERROR " + r["error"][:80] if "error" in r else
                                            f"方法 {'✓' if r['method_ok'] else '✗'}（{r['answer'].get('method')} / 正解 {gt['method']}）"
                                            f" 結論 {'✓' if r['conclusion_ok'] else '✗'}"))
    return res


def summary(res):
    rows = [r for r in res.values() if "error" not in r]
    done = {i for i in {r["id"] for r in rows} if sum(1 for r in rows if r["id"] == i) == 3}
    rows = [r for r in rows if r["id"] in done]   # 只統計三個版本都跑完的題目，比較才公平
    df = pd.DataFrame([{"版本": r["version"], "題型": "陷阱題" if r["gt"]["trap"] else "一般題",
                        "方法正確": r["method_ok"], "結論正確": r["conclusion_ok"]} for r in rows])
    if df.empty: return df
    t = df.groupby(["版本", "題型"]).agg(題數=("方法正確", "size"), 方法正確率=("方法正確", "mean"),
                                         結論正確率=("結論正確", "mean")).reset_index()
    t["方法正確率"] = (t["方法正確率"]*100).round(0).astype(int).astype(str) + "%"
    t["結論正確率"] = (t["結論正確率"]*100).round(0).astype(int).astype(str) + "%"
    return t
