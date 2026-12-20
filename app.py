"""統計分析顧問 Agent — 網頁介面（Gradio）。在 Colab 或 Hugging Face Spaces 上執行。"""
import os, json, html, threading, queue, tempfile, time
import pandas as pd
import gradio as gr
from statagent import engine, cases, report
from statagent.agent import StatAgent

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
HERE = os.path.dirname(os.path.abspath(__file__))
_kb = None
def kb():
    global _kb
    if _kb is None:
        from statagent.kb import TextbookKB
        _kb = TextbookKB()
    return _kb

def client():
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
    "學生打工時數（模擬・右偏分布）": ("sim_parttime_hours", "男女生的每週打工時數有差嗎？"),
    "打工時數與年級（模擬・混淆變數）": ("trap_confounder_year", "男生的打工時數是不是比女生多？"),
    "五個系的 GPA（模擬・多重比較）": ("trap_multiple_gpa", "五個系的 GPA 兩兩比較，哪幾個系之間有差異？"),
    "各年級睡眠時數（模擬）": ("sim_sleep_by_year", "不同年級的睡眠時數有差異嗎？"),
}
ICON = {"question": "❓", "inspect": "🔎", "search": "📖", "check": "🧪", "switch": "🔁", "analysis": "📊",
        "review": "✅", "review_fail": "⚠️", "replan": "🧭", "reject": "⛔", "final": "🏁", "error": "❌"}
LABEL = report.KIND

def timeline(trace):
    items = []
    for s in trace:
        cls = s["kind"]
        extra = ""
        if s["kind"] == "search" and s["detail"]:
            extra = "<div class='sub'>" + "<br>".join(f"#{d['id']}　{html.escape(d['book'].split(' (')[0])}｜{html.escape(d['section'][:70])}"
                                                   for d in s["detail"][:3]) + "</div>"
        if s["kind"] == "check" and s["detail"]:
            extra = "<div class='sub'>" + "<br>".join(f"{'✔' if c['passed'] else '✘'} {html.escape(c['check'])}" for c in s["detail"]) + "</div>"
        items.append(f"<div class='st {cls}'><span class='ic'>{ICON.get(cls, '•')}</span><div><b>{LABEL.get(cls, cls)}</b>　"
                     f"{html.escape(s['title'])}{extra}</div></div>")
    return "<div class='tl'>" + "".join(items) + "</div>"

def load_sample(name):
    ds, q = SAMPLES[name]
    df = D[ds]
    return df, df.head(50), q, f"**{name}**　{len(df)} 筆 × {df.shape[1]} 欄"

def load_upload(f):
    df = pd.read_csv(f.name if hasattr(f, "name") else f)
    return df, df.head(50), "", f"**上傳的資料**　{len(df)} 筆 × {df.shape[1]} 欄"

def analyze(df, question, ds_label):
    if df is None or question.strip() == "":
        yield "<p>請先選資料並輸入問題。</p>", "", None; return
    q = queue.Queue(); box = {}
    agent = StatAgent(df, kb(), client(), model=MODEL, log=lambda s: q.put(1))
    th = threading.Thread(target=lambda: box.update(res=agent.run(question)), daemon=True); th.start()
    while th.is_alive():
        try: q.get(timeout=0.4)
        except queue.Empty: pass
        yield timeline(agent.trace), "<p class='wait'>Agent 分析中…</p>", None
    doc = report.build(agent, question, ds_label.replace("*", ""))
    path = os.path.join(tempfile.gettempdir(), f"report_{int(time.time())}.html")
    open(path, "w", encoding="utf8").write(doc)
    frame = f"<iframe srcdoc=\"{html.escape(doc)}\" style='width:100%;height:1100px;border:1px solid #e4e7ec;border-radius:12px;background:#fff'></iframe>"
    yield timeline(agent.trace), frame, path

def eval_tab():
    p = os.path.join(HERE, "eval_results.json")
    if not os.path.exists(p): return pd.DataFrame(), pd.DataFrame(), None
    from statagent import evaluate
    res = json.load(open(p, encoding="utf8"))
    summ = evaluate.summary(res)
    rows = []
    for k, r in sorted(res.items()):
        if "error" in r: continue
        rows.append({"題號": r["id"], "版本": r["version"], "問題": r["gt"]["question"], "正解方法": r["gt"]["method"],
                     "回答方法": r["answer"].get("method"), "方法": "✔" if r["method_ok"] else "✘",
                     "結論": "✔" if r["conclusion_ok"] else "✘"})
    det = pd.DataFrame(rows)
    chart = None
    if not summ.empty:
        c = summ.copy(); c["正確率"] = c["結論正確率"].str.rstrip("%").astype(int); c["組別"] = c["版本"] + "・" + c["題型"]
        chart = c[["組別", "正確率", "題型", "版本"]]
    return summ, det, chart

CSS = """
.tl{display:flex;flex-direction:column;gap:6px;max-height:640px;overflow:auto}
.st{display:flex;gap:10px;padding:8px 12px;border-radius:10px;background:var(--block-background-fill);border:1px solid var(--border-color-primary);font-size:14px}
.st .ic{font-size:18px}.st .sub{font-size:12px;opacity:.75;margin-top:2px}
.st.switch,.st.review_fail,.st.reject{border-color:#f04438;background:rgba(240,68,56,.08)}
.st.replan{border-color:#f79009;background:rgba(247,144,9,.08)} .st.final{border-color:#12b76a;background:rgba(18,183,106,.08)}
.hero h1{font-size:30px;margin-bottom:0} .hero p{opacity:.8}
.wait{opacity:.7}
"""

ABOUT = open(os.path.join(HERE, "ABOUT.md"), encoding="utf8").read() if os.path.exists(os.path.join(HERE, "ABOUT.md")) else ""
HOW = open(os.path.join(HERE, "HOW.md"), encoding="utf8").read() if os.path.exists(os.path.join(HERE, "HOW.md")) else ""

with gr.Blocks(title="統計分析顧問 Agent") as demo:
    gr.HTML("<div class='hero'><h1>📈 統計分析顧問 Agent</h1><p>會查課本、會檢查假設、會懷疑自己的資料分析助手</p></div>")
    state_df = gr.State(None)
    with gr.Tab("🔍 開始分析"):
        with gr.Row():
            with gr.Column(scale=5):
                sample = gr.Dropdown(list(SAMPLES), label="選一份範例資料", value=list(SAMPLES)[0])
                up = gr.File(label="或上傳自己的 CSV", file_types=[".csv"], height=110)
                info = gr.Markdown()
                preview = gr.Dataframe(label="資料預覽（前 50 筆）", interactive=False, max_height=260)
                question = gr.Textbox(label="你的問題", lines=2)
                go = gr.Button("開始分析", variant="primary")
            with gr.Column(scale=6):
                gr.Markdown("### Agent 的思考路徑")
                tl = gr.HTML("<p style='opacity:.6'>按下「開始分析」後，這裡會即時顯示每一步。</p>")
        gr.Markdown("### 分析報告")
        rep = gr.HTML()
        dl = gr.File(label="下載 HTML 報告")
        sample.change(load_sample, sample, [state_df, preview, question, info])
        up.upload(load_upload, up, [state_df, preview, question, info])
        go.click(analyze, [state_df, question, info], [tl, rep, dl])
        demo.load(load_sample, sample, [state_df, preview, question, info])
    with gr.Tab("📊 測試結果"):
        gr.Markdown("同一組 24 題（13 題模擬、6 題真實資料、5 題陷阱題），比較三種版本：**V1 只用 LLM**、**V2 LLM＋RAG**、**V3 完整 Agent**。")
        s1 = gr.Dataframe(label="各版本正確率", interactive=False)
        ch = gr.BarPlot(x="組別", y="正確率", color="版本", label="結論正確率（%）", y_lim=[0, 100])
        s2 = gr.Dataframe(label="逐題結果", interactive=False, max_height=420)
        demo.load(eval_tab, None, [s1, s2, ch])
    with gr.Tab("⚙️ 運作原理"):
        gr.Markdown(HOW)
    with gr.Tab("💡 關於這個專案"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.queue().launch(css=CSS, share=bool(os.environ.get("COLAB_RELEASE_TAG")), theme=gr.themes.Soft())
