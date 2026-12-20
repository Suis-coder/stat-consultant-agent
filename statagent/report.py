"""把 Agent 的結果組成一份 HTML 分析報告（含圖表、假設檢查、審查結果與課本出處）。"""
import base64, io, html, datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import engine

# Colab／HF Spaces：apt 裝好 Noto CJK 後，matplotlib 的字型快取不會自動更新，所以直接把字型檔加進去
import glob as _glob
from matplotlib import font_manager as _fm
for _f in _glob.glob("/usr/share/fonts/**/NotoSansCJK*.tt[cf]", recursive=True) + _glob.glob("/usr/share/fonts/**/NotoSansTC*.[ot]tf", recursive=True):
    try: _fm.fontManager.addfont(_f)
    except Exception: pass
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC",
                                   "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KIND = {"question": "問題", "plan": "理解問題", "inspect": "看資料", "search": "查課本", "check": "檢查假設", "switch": "換方法",
        "analysis": "分析", "review": "審查", "review_fail": "審查不通過", "replan": "重新規劃",
        "reject": "退回", "final": "完成", "error": "錯誤"}


def figure(df, plan, stratify_by=None):
    t, y, x = plan["type"], plan["y"], plan["x"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=130)
    pal = ["#2a6f97", "#e07a5f", "#81b29a", "#f2cc8f", "#6d597a", "#3d405b", "#b56576", "#457b9d"]
    d = df[[c for c in {x, y, stratify_by} if c]].dropna()
    if t in ("two_group", "multi_group"):
        lv = list(d[x].astype(str).value_counts().index)
        data = [d[d[x].astype(str) == l][y] for l in lv]
        bp = ax.boxplot(data, tick_labels=lv, patch_artist=True, widths=0.5)
        for p, c in zip(bp["boxes"], pal): p.set_facecolor(c); p.set_alpha(0.55)
        ax.set_xlabel(x); ax.set_ylabel(y)
    elif t == "categorical":
        if stratify_by:
            tab = d.groupby([stratify_by, x])[y].apply(lambda s: (s.astype(str) == sorted(s.astype(str).unique())[0]).mean()).unstack()
            tab.plot(kind="bar", ax=ax, color=pal[:tab.shape[1]], rot=0)
            ax.set_ylabel(f"{y} = {sorted(d[y].astype(str).unique())[0]} 的比例"); ax.set_xlabel(stratify_by)
        else:
            prop = pd.crosstab(d[x].astype(str), d[y].astype(str), normalize="index")
            prop.plot(kind="bar", stacked=True, ax=ax, color=pal[:prop.shape[1]], rot=0)
            ax.set_ylabel("比例"); ax.set_xlabel(x)
        ax.legend(fontsize=8, frameon=False)
    else:
        if stratify_by:
            for (lv, sub), c in zip(d.groupby(stratify_by), pal):
                ax.scatter(sub[x], sub[y], s=12, alpha=0.6, color=c, label=str(lv))
                b = np.polyfit(sub[x], sub[y], 1); xs = np.linspace(sub[x].min(), sub[x].max(), 10)
                ax.plot(xs, np.polyval(b, xs), color=c, lw=2)
            ax.legend(fontsize=8, frameon=False, title=stratify_by)
        else:
            ax.scatter(d[x], d[y], s=12, alpha=0.6, color=pal[0])
        b = np.polyfit(d[x], d[y], 1); xs = np.linspace(d[x].min(), d[x].max(), 10)
        ax.plot(xs, np.polyval(b, xs), color="#222", lw=2, ls="--", label="整體")
        ax.set_xlabel(x); ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _md(s):
    """極簡 Markdown → HTML（粗體、清單、段落），避免額外套件。"""
    import re
    s = re.sub(r"^\s*\**結論（Markdown）\**\s*$", "", s, flags=re.M)   # LLM 有時會多寫一個標題
    s = re.sub(r"^\s*>\s?", "", s, flags=re.M)                          # 去掉引用符號
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    out, inlist = [], False
    for line in s.splitlines():
        l = line.strip()
        if re.match(r"^#{1,4} ", l):
            if inlist: out.append("</ul>"); inlist = False
            out.append(f"<h4>{l.lstrip('#').strip()}</h4>"); continue
        if l.startswith(("- ", "* ")) or re.match(r"^\d+\. ", l):
            if not inlist: out.append("<ul>"); inlist = True
            out.append("<li>" + re.sub(r"^([-*]|\d+\.) ", "", l) + "</li>"); continue
        if inlist: out.append("</ul>"); inlist = False
        if l: out.append(f"<p>{l}</p>")
    if inlist: out.append("</ul>")
    return "\n".join(out)


def _checks_table(checks):
    rows = []
    for c in checks:
        det = []
        for k in ("n", "shapiro_p", "skew", "p", "min_expected", "count"):
            if c.get(k) is not None: det.append(f"{k}={c[k]}")
        rows.append(f"<tr><td>{html.escape(c['check'])}</td><td>{', '.join(det)}</td>"
                    f"<td class='{'ok' if c['passed'] else 'bad'}'>{'通過' if c['passed'] else '未通過'}</td>"
                    f"<td class='muted'>{html.escape(c['rule'])}</td></tr>")
    return "<table><tr><th>檢查</th><th>數值</th><th>結果</th><th>規則</th></tr>" + "".join(rows) + "</table>"


def build(agent, question, dataset_name="使用者上傳的資料"):
    a = agent
    main = next((r for r in a.analyses if "stratum" not in r), None)
    fin = a.final or {"answer": "（Agent 未完成）", "citations": {}}
    figs = []
    if main:
        figs.append(("整體", figure(a.df, main["plan"])))
        for s in a.stratified[-1:]:
            figs.append((f"依 {s['by']} 分層", figure(a.df, s["plan"], s["by"])))
    steps = "".join(f"<li class='k-{s['kind']}'><span class='tag'>{KIND.get(s['kind'], s['kind'])}</span>"
                    f"{html.escape(s['title'])}</li>" for s in a.trace)
    res = ""
    if main:
        r = main["result"]; eff = r.get("effect") or {}
        sup = "".join(f"<div class='warn'>規則 R1：{html.escape(x['method_name'])} 的結果已封鎖，原因：{html.escape(x['reason'])}</div>"
                      for x in main["suppressed"])
        res = (f"<h3>使用方法：{html.escape(main['method_name'])}</h3>{sup}"
               f"<div class='kpis'><div><b>{r['statistic']}</b><span>檢定統計量</span></div>"
               f"<div><b>{r['p']:.4g}</b><span>p 值</span></div>"
               f"<div><b>{eff.get('value', '—')}</b><span>{html.escape(str(eff.get('name', '效果量')))}</span></div>"
               f"<div><b>{'顯著' if main['significant'] else '不顯著'}</b><span>α = 0.05</span></div></div>"
               + _checks_table(main["checks"]))
        if main.get("posthoc"):
            ph = main["posthoc"]
            res += (f"<h4>事後比較（Bonferroni 校正，共 {ph['n_comparisons']} 組比較）</h4><table><tr><th>比較</th>"
                    f"<th>原始 p</th><th>校正後 p</th><th></th></tr>" +
                    "".join(f"<tr><td>{p['pair']}</td><td>{p['p_raw']:.4g}</td><td>{p['p_bonf']:.4g}</td>"
                            f"<td>{'顯著' if p['significant'] else ''}</td></tr>" for p in ph["pairs"]) + "</table>")
    conf = ""
    if a.confounders:
        for c in a.confounders:
            badge = {"reversal": "<span class='bad'>方向反轉（辛普森悖論）</span>",
                     "attenuated": "<span class='bad'>效果大幅縮小（疑似混淆）</span>"}.get(c["flag"], "<span class='ok'>沒有反轉</span>")
            conf += (f"<p>依 <b>{html.escape(c['stratum'])}</b> 分層：{badge}　整體 {html.escape(c['overall']['what'])} = "
                     f"{c['overall']['value']}，分層調整後 = {c['adjusted']}</p>")
    elif a.confounders == []:
        conf = "<p class='muted'>資料中沒有其他類別變數，無法檢查混淆變數。</p>"
    cites = ""
    for m, ids in fin["citations"].items():
        for i in ids:
            h = a.seen_chunks.get(i)
            if not h: continue
            cites += (f"<li><b>{html.escape(engine.METHOD_INFO.get(m, {}).get('name', m))}</b>：{html.escape(h['book'])}，"
                      f"{html.escape(h['section'])}　<a href='{h['url']}' target='_blank'>連結</a>"
                      f"<blockquote>{html.escape(h['text'][:420])}…</blockquote></li>")
    rc = ""
    for nm, code in getattr(a, "r_code", []) or []:
        rc += f"<p><b>{html.escape(nm)}</b></p><pre>{html.escape(code)}</pre>"
    imgs = "".join(f"<figure><img src='data:image/png;base64,{b}'/><figcaption>{t}</figcaption></figure>" for t, b in figs)
    return f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>統計分析報告</title>
<style>
body{{font-family:'Noto Sans TC','PingFang TC','Microsoft JhengHei',sans-serif;max-width:900px;margin:32px auto;padding:0 20px;color:#1d2433;line-height:1.7}}
h1{{font-size:26px;margin-bottom:4px}} h2{{font-size:20px;border-bottom:2px solid #1d2433;padding-bottom:4px;margin-top:36px}}
.muted{{color:#667085;font-size:14px}} table{{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}}
td,th{{border:1px solid #d0d5dd;padding:6px 8px;text-align:left}} th{{background:#f2f4f7}}
.ok{{color:#067647;font-weight:700}} .bad{{color:#b42318;font-weight:700}}
.warn{{background:#fef3f2;border-left:4px solid #b42318;padding:8px 12px;margin:8px 0;font-size:14px}}
.kpis{{display:flex;gap:12px;margin:12px 0}} .kpis div{{flex:1;background:#f2f4f7;border-radius:10px;padding:10px;text-align:center}}
.kpis b{{display:block;font-size:20px}} .kpis span{{font-size:12px;color:#667085}}
ol.steps{{padding-left:20px;font-size:14px}} .tag{{display:inline-block;min-width:68px;font-size:12px;background:#1d2433;color:#fff;border-radius:4px;padding:0 6px;margin-right:8px;text-align:center}}
.k-switch .tag,.k-review_fail .tag,.k-reject .tag{{background:#b42318}} .k-replan .tag{{background:#b54708}} .k-final .tag{{background:#067647}}
figure{{margin:12px 0;text-align:center}} img{{max-width:640px;width:100%}} figcaption{{font-size:13px;color:#667085}}
pre{{background:#1d2433;color:#e4e7ec;padding:10px 14px;border-radius:8px;font-size:13px;overflow:auto}}
blockquote{{font-size:13px;color:#475467;border-left:3px solid #d0d5dd;margin:6px 0;padding-left:10px}}
</style></head><body>
<h1>統計分析報告</h1><div class="muted">{html.escape(dataset_name)}　·　{datetime.date.today()}　·　由統計分析顧問 Agent 產生</div>
<h2>問題</h2><p>{html.escape(question)}</p>
<h2>結論</h2>{_md(fin['answer'])}
<h2>分析結果</h2>{imgs}{res}
<h2>規則審查：混淆變數</h2>{conf or '<p class="muted">未執行</p>'}
<h2>在 R 裡怎麼寫</h2>{rc or '<p class="muted">—</p>'}
<h2>Agent 的思考路徑</h2><ol class="steps">{steps}</ol>
<h2>課本出處</h2><ul>{cites or '<li class="muted">無</li>'}</ul>
<p class="muted">課本：OpenIntro Statistics 4e（CC BY-SA 3.0）、Learning Statistics with R（Navarro，CC BY-SA 4.0）。</p>
</body></html>"""
