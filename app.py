"""統計分析顧問 — 網頁介面（Gradio）。在 Colab 或 Hugging Face Spaces 上執行。
網頁版每次分析只呼叫 LLM 兩次（理解問題、寫白話結論）；額度用完會自動切換成手動模式。"""
import os, json, html, threading, queue, tempfile, time
import pandas as pd
import gradio as gr
from statagent import engine, cases, report, methods
from statagent.pipeline import WebPipeline

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("GROQ_MODELS", "openai/gpt-oss-20b,qwen/qwen3.8-27b,openai/gpt-oss-120b").split(",")
_kb = None
def kb():
    global _kb
    if _kb is None:
        from statagent.kb import TextbookKB
        _kb = TextbookKB()
    return _kb

def client():
    if not os.environ.get("GROQ_API_KEY"): return None
    from groq import Groq
    return Groq(api_key=os.environ["GROQ_API_KEY"])

# ---------- 範例資料集 ----------
D = cases.load_all(); cases.ground_truth(D)
SAMPLES = {
    "UC Berkeley 1973 研究所錄取（真實資料・辛普森悖論）": ("berkeley", "男女生的研究所錄取率有差嗎？是否有性別歧視？"),
    "Palmer Penguins 企鵝（真實資料）": ("penguins", "企鵝的嘴喙長度和嘴喙深度是正相關還是負相關？"),
    "北卡新生兒 births14（真實資料）": ("births14", "媽媽有沒有抽菸，寶寶出生體重有差嗎？"),
    "履歷回電實驗 resume（真實資料）": ("resume", "履歷上的姓名種族不同，收到回電的比例有差嗎？"),
    "教學評鑑 evals（真實資料）": ("evals", "老師的外貌分數和教學評鑑分數有關嗎？"),
    "高中生成績 hsb2（真實資料）": ("hsb2", "不同學程（prog）的學生數學成績有差嗎？"),
    "學生打工時數（模擬・右偏分布）": ("sim_parttime_hours", "男女生的每週打工時數有差嗎？"),
    "打工時數與年級（模擬・混淆變數）": ("trap_confounder_year", "男生的打工時數是不是比女生多？"),
    "五個系的 GPA（模擬・多重比較）": ("trap_multiple_gpa", "五個系的 GPA 兩兩比較，哪幾個系之間有差異？"),
    "各年級睡眠時數（模擬）": ("sim_sleep_by_year", "不同年級的睡眠時數有差異嗎？"),
}
ICON = {"question": "❓", "inspect": "🔎", "plan": "🧠", "search": "📖", "check": "🧪", "switch": "🔁", "analysis": "📊",
        "review": "✅", "review_fail": "⚠️", "replan": "🧭", "reject": "⛔", "final": "🏁", "error": "❌"}
TYPE_LABEL = {"two_group": "兩組比較（數值 y、兩組 x）", "multi_group": "多組比較（數值 y、三組以上 x）",
              "categorical": "類別關聯（兩個類別變數）", "correlation": "相關（兩個數值變數）", "regression": "迴歸（用 x 預測 y）"}

def timeline(trace):
    items = []
    for s in trace:
        k = s["kind"]; extra = ""
        if k == "search" and s["detail"]:
            extra = "<div class='sub'>" + "<br>".join(f"#{d['id']}　{html.escape(d['book'].split(' (')[0])}｜{html.escape(d['section'][:70])}"
                                                   for d in s["detail"][:3]) + "</div>"
        if k == "check" and s["detail"]:
            extra = "<div class='sub'>" + "<br>".join(f"{'✔' if c['passed'] else '✘'} {html.escape(c['check'])}" for c in s["detail"]) + "</div>"
        items.append(f"<div class='st {k}'><span class='ic'>{ICON.get(k, '•')}</span><div><b>{report.KIND.get(k, k)}</b>　"
                     f"{html.escape(s['title'])}{extra}</div></div>")
    return "<div class='tl'>" + "".join(items) + "</div>"

def _cols(df):
    return gr.update(choices=list(df.columns), value=None), gr.update(choices=list(df.columns), value=None)

def load_sample(name):
    ds, q = SAMPLES[name]; df = D[ds]
    return (df, df.head(50), q, f"**{name}**　{len(df)} 筆 × {df.shape[1]} 欄", *_cols(df))

def load_upload(f):
    df = pd.read_csv(f.name if hasattr(f, "name") else f)
    return (df, df.head(50), "", f"**上傳的資料**　{len(df)} 筆 × {df.shape[1]} 欄", *_cols(df))

def analyze(df, question, ds_label, mtype, my, mx):
    if df is None:
        yield "<p>請先選資料。</p>", "", None; return
    manual = None
    if mtype and my and mx:
        manual = {"type": [k for k, v in TYPE_LABEL.items() if v == mtype][0], "y": my, "x": mx}
    elif not question.strip():
        yield "<p>請輸入問題，或在「手動設定」選好分析類型與變數。</p>", "", None; return
    q = queue.Queue()
    pipe = WebPipeline(df, kb(), client(), models=MODELS, log=lambda s: q.put(1))
    th = threading.Thread(target=lambda: pipe.run(question or "（手動設定）", manual_plan=manual), daemon=True); th.start()
    while th.is_alive():
        try: q.get(timeout=0.4)
        except queue.Empty: pass
        yield timeline(pipe.trace), "<p class='wait'>分析中…</p>", None
    if not pipe.final:
        yield timeline(pipe.trace), "", None; return
    doc = report.build(pipe, question or "（手動設定）", ds_label.replace("*", ""))
    path = os.path.join(tempfile.gettempdir(), f"report_{int(time.time())}.html")
    open(path, "w", encoding="utf8").write(doc)
    frame = f"<iframe srcdoc=\"{html.escape(doc)}\" style='width:100%;height:1100px;border:1px solid #e4e7ec;border-radius:12px;background:#fff'></iframe>"
    yield timeline(pipe.trace), frame, path

# ---------- 決策樹 ----------
TREE = {
    "q1": ("你的反應變數（想比較／預測的東西）是？", {"數值（例如分數、時數）": "q2", "類別（例如是否錄取）": "q_cat"}),
    "q2": ("你想做什麼？", {"比較不同組別": "q3", "看兩個數值變數的關係": "q_rel"}),
    "q3": ("有幾組？", {"兩組": "q4_two", "三組以上": "q4_multi"}),
    "q4_two": ("每一組的資料近似常態嗎？（n ≥ 30 且沒有嚴重偏態也算）", {"是": "q5_two", "否／不確定": "mann_whitney"}),
    "q5_two": ("兩組的變異數相等嗎？（Levene 檢定 p > 0.05）", {"相等": "student_t", "不相等／不確定": "welch_t"}),
    "q4_multi": ("每一組的資料近似常態嗎？", {"是": "q5_multi", "否／不確定": "kruskal"}),
    "q5_multi": ("各組變異數相等嗎？", {"相等": "anova", "不相等／不確定": "welch_anova"}),
    "q_rel": ("你想要？", {"相關係數（關聯強度）": "q_cor", "迴歸（用 x 預測 y）": "q_reg"}),
    "q_cor": ("兩個變數都近似常態、沒有極端值嗎？", {"是": "pearson", "否／不確定": "spearman"}),
    "q_reg": ("殘差的變異數一致嗎？（殘差圖沒有喇叭狀）", {"是": "ols", "否": "ols_hc3"}),
    "q_cat": ("每一格的期望次數都 ≥ 5 嗎？", {"是": "chi2", "否，而且是 2×2 表": "fisher", "否，表格大於 2×2": "chi2_mc"}),
}
_CH = json.load(open(os.path.join(HERE, "data", "kb_chunks.json"), encoding="utf8"))

def card_html(k):
    c = methods.CARDS[k]; a = methods.anchors().get(k); src = ""
    if a is not None:
        ch = _CH[a]
        src = (f"<div class='src'>📖 {html.escape(ch['book'])}｜{html.escape(ch['section'])}　"
               f"<a href='{ch['url']}' target='_blank'>開啟課本</a></div>")
    return (f"<div class='card'><div class='fam'>{c['family']}</div><h3>{c['name']}</h3><p>{c['use']}</p>"
            f"<p><b>前提假設</b></p><ul>{''.join(f'<li>{x}</li>' for x in c['assume'])}</ul>"
            f"<p><b>違反時改用</b>：{c['fallback']}</p><p><b>R 寫法</b></p><pre>{html.escape(methods.r_code(k, {'y':'y','x':'x'}))}</pre>{src}</div>")

def tree_step(path):
    node = "q1"
    for ans in path:
        node = TREE[node][1][ans]
        if node not in TREE: break
    trail = "<p class='trail'>" + " → ".join(html.escape(p) for p in path) + "</p>" if path else ""
    if node in TREE:
        q, opts = TREE[node]
        return gr.update(label=q, choices=list(opts), value=None, visible=True), trail, path
    return gr.update(visible=False), trail + "<h3>👉 建議使用</h3>" + card_html(node), path

def tree_pick(ans, path):
    if not ans: return gr.update(), gr.update(), path
    return tree_step(path + [ans])

# ---------- 測試結果 ----------
def eval_tab():
    p = os.path.join(HERE, "eval_results.json")
    if not os.path.exists(p): return pd.DataFrame({"說明": ["尚未執行比較實驗"]}), pd.DataFrame(), None
    from statagent import evaluate
    res = json.load(open(p, encoding="utf8"))
    summ = evaluate.summary(res)
    rows = [{"題號": r["id"], "版本": r["version"], "問題": r["gt"]["question"], "正解方法": r["gt"]["method"],
             "回答方法": r["answer"].get("method"), "方法": "✔" if r["method_ok"] else "✘", "結論": "✔" if r["conclusion_ok"] else "✘"}
            for k, r in sorted(res.items()) if "error" not in r]
    chart = None
    if not summ.empty:
        c = summ.copy(); c["正確率"] = c["結論正確率"].str.rstrip("%").astype(int); c["組別"] = c["版本"] + "・" + c["題型"]
        chart = c[["組別", "正確率", "題型", "版本"]]
    return summ, pd.DataFrame(rows), chart

CSS = """
.tl{display:flex;flex-direction:column;gap:6px;max-height:640px;overflow:auto}
.st{display:flex;gap:10px;padding:8px 12px;border-radius:10px;background:var(--block-background-fill);border:1px solid var(--border-color-primary);font-size:14px}
.st .ic{font-size:18px}.st .sub{font-size:12px;opacity:.75;margin-top:2px}
.st.switch,.st.review_fail,.st.reject,.st.error{border-color:#f04438;background:rgba(240,68,56,.08)}
.st.replan{border-color:#f79009;background:rgba(247,144,9,.08)} .st.final{border-color:#12b76a;background:rgba(18,183,106,.08)}
.hero h1{font-size:30px;margin-bottom:0} .hero p{opacity:.8} .wait{opacity:.7}
.card{border:1px solid var(--border-color-primary);border-radius:14px;padding:16px 20px;background:var(--block-background-fill)}
.card h3{margin:2px 0 6px} .card .fam{font-size:12px;opacity:.7}
.card pre{background:#1d2433;color:#e4e7ec;padding:10px;border-radius:8px;font-size:13px;white-space:pre-wrap}
.card .src{font-size:13px;opacity:.8;margin-top:6px} .trail{opacity:.7}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
"""
_md = lambda f: open(os.path.join(HERE, f), encoding="utf8").read() if os.path.exists(os.path.join(HERE, f)) else ""

with gr.Blocks(title="統計分析顧問") as demo:
    gr.HTML("<div class='hero'><h1>📈 統計分析顧問</h1><p>會查課本、會檢查假設、會懷疑自己的資料分析助手——也教你在 R 裡怎麼寫</p></div>")
    state_df = gr.State(None)
    with gr.Tab("🔍 分析我的資料"):
        with gr.Row():
            with gr.Column(scale=5):
                sample = gr.Dropdown(list(SAMPLES), label="選一份範例資料", value=list(SAMPLES)[0])
                up = gr.File(label="或上傳自己的 CSV", file_types=[".csv"], height=110)
                info = gr.Markdown()
                preview = gr.Dataframe(label="資料預覽（前 50 筆）", interactive=False, max_height=240)
                question = gr.Textbox(label="用一句話問你的問題", lines=2)
                with gr.Accordion("手動設定（不使用 LLM；額度用完時也能用）", open=False):
                    mtype = gr.Dropdown(list(TYPE_LABEL.values()), label="分析類型")
                    with gr.Row():
                        my = gr.Dropdown([], label="反應變數 y"); mx = gr.Dropdown([], label="分組／解釋變數 x")
                go = gr.Button("開始分析", variant="primary")
            with gr.Column(scale=6):
                gr.Markdown("### 分析過程")
                tl = gr.HTML("<p style='opacity:.6'>按下「開始分析」後，這裡會即時顯示每一步。</p>")
        gr.Markdown("### 分析報告")
        rep = gr.HTML(); dl = gr.File(label="下載 HTML 報告")
        outs = [state_df, preview, question, info, my, mx]
        sample.change(load_sample, sample, outs); up.upload(load_upload, up, outs)
        go.click(analyze, [state_df, question, info, mtype, my, mx], [tl, rep, dl])
        demo.load(load_sample, sample, outs)
    with gr.Tab("🧭 我該用哪個檢定？"):
        gr.Markdown("回答幾個問題，找到適合的統計方法、它的前提假設、課本出處和 R 寫法。")
        path = gr.State([])
        choice = gr.Radio(label=TREE["q1"][0], choices=list(TREE["q1"][1]))
        result = gr.HTML()
        restart = gr.Button("重新開始")
        choice.change(tree_pick, [choice, path], [choice, result, path])
        restart.click(lambda: tree_step([]), None, [choice, result, path])
    with gr.Tab("📚 方法小百科"):
        gr.HTML("<div class='cards'>" + "".join(card_html(k) for k in methods.CARDS) + "</div>")
    with gr.Tab("📊 測試結果"):
        gr.Markdown("同一組題目比較三種版本：**V1 只用 LLM**、**V2 LLM＋RAG**、**V3 完整 Agent**（RAG＋假設檢查＋規則審查），模型皆為 gpt-oss-120b。"
                    "受 Groq 免費額度（每天 100 次）限制，目前完成 7 題（5 題一般題＋2 題陷阱題）；正確率只統計三個版本都跑完的題目。")
        s1 = gr.Dataframe(label="各版本正確率", interactive=False)
        ch = gr.BarPlot(x="組別", y="正確率", color="版本", label="結論正確率（%）", y_lim=[0, 100])
        s2 = gr.Dataframe(label="逐題結果", interactive=False, max_height=420)
        demo.load(eval_tab, None, [s1, s2, ch])
    with gr.Tab("⚙️ 運作原理"):
        gr.Markdown(_md("HOW.md"))
    with gr.Tab("💡 關於"):
        gr.Markdown(_md("ABOUT.md"))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))   # Render 等主機會指定 PORT
    demo.queue().launch(css=CSS, theme=gr.themes.Soft(), share=bool(os.environ.get("COLAB_RELEASE_TAG")),
                        server_name="0.0.0.0" if os.environ.get("PORT") else None, server_port=port)
