"""測試題組：一般題（標準答案已知）＋陷阱題（辛普森悖論、混淆變數、多重比較）。
模擬資料用固定亂數種子；真實資料來自 OpenIntro 資料集、Palmer Penguins、UC Berkeley 1973。"""
import os, numpy as np, pandas as pd
from . import engine
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _sim():
    r = np.random.default_rng
    D = {}
    g = r(2); D["sim_score_by_class"] = pd.DataFrame({"班級": ["甲"]*25 + ["乙"]*25,
        "分數": np.r_[g.normal(72, 8, 25), g.normal(78, 8, 25)].round(1)})
    g = r(2); D["sim_reaction_unequal"] = pd.DataFrame({"組別": ["咖啡"]*20 + ["對照"]*20,
        "反應時間": np.r_[g.normal(300, 10, 20), g.normal(315, 45, 20)].round(1)})
    g = r(3); D["sim_parttime_hours"] = pd.DataFrame({"性別": ["男"]*60 + ["女"]*60,
        "每週打工時數": np.r_[g.exponential(6, 60), g.exponential(10, 60)].round(1)})
    g = r(4); D["sim_sleep_by_year"] = pd.DataFrame({"年級": np.repeat(["大一", "大二", "大三"], 30),
        "睡眠時數": np.r_[g.normal(7.2, .8, 30), g.normal(6.8, .8, 30), g.normal(6.3, .8, 30)].round(2)})
    g = r(5); D["sim_spend_unequal"] = pd.DataFrame({"商圈": np.repeat(["公館", "西門", "信義"], 25),
        "消費金額": np.r_[g.normal(300, 20, 25), g.normal(320, 60, 25), g.normal(350, 120, 25)].round(0)})
    g = r(6); D["sim_wait_skewed"] = pd.DataFrame({"窗口": np.repeat(["A", "B", "C"], 40),
        "等待分鐘": np.r_[g.exponential(3, 40), g.exponential(5, 40), g.exponential(4, 40)].round(1)})
    g = r(1); n = 400; m = g.choice(["文組", "理組"], n)
    D["sim_major_club"] = pd.DataFrame({"組別": m, "有參加社團": np.where(g.random(n) < np.where(m == "文組", .62, .48), "是", "否")})
    g = r(8); D["sim_vaccine_small"] = pd.DataFrame({"組別": ["實驗"]*14 + ["對照"]*14,
        "感染": ["是"]*1 + ["否"]*13 + ["是"]*7 + ["否"]*7})
    g = r(9); n = 45
    D["sim_dorm_pref"] = pd.DataFrame({"宿舍": g.choice(["男一", "女二", "研三"], n, p=[.5, .35, .15]),
        "早餐": g.choice(["中式", "西式", "不吃"], n, p=[.5, .3, .2])})
    g = r(10); x = g.normal(170, 7, 80); D["sim_height_weight"] = pd.DataFrame({"身高": x.round(1),
        "體重": (0.9*x - 90 + g.normal(0, 5, 80)).round(1)})
    g = r(11); x = g.exponential(2, 80); D["sim_screen_skewed"] = pd.DataFrame({"每日手機時數": x.round(2),
        "每月網購次數": (np.exp(0.5*x)*g.lognormal(0, .5, 80)).round(1)})
    g = r(12); x = g.uniform(0, 20, 100); D["sim_study_score"] = pd.DataFrame({"讀書時數": x.round(1),
        "考試分數": (50 + 2*x + g.normal(0, 6, 100)).round(1)})
    g = r(13); x = g.uniform(1, 30, 120); D["sim_income_spend"] = pd.DataFrame({"月收入千元": x.round(1),
        "外食支出千元": (1 + .25*x + g.normal(0, .08*x, 120)).round(2)})
    # 陷阱：混淆變數。打工時數男女有差，其實是因為男生樣本多為大四（大四打工多）
    g = r(14); n = 200; sex = g.choice(["男", "女"], n); yr = np.where(sex == "男", g.choice(["大一", "大四"], n, p=[.25, .75]),
                                                                    g.choice(["大一", "大四"], n, p=[.75, .25]))
    D["trap_confounder_year"] = pd.DataFrame({"性別": sex, "年級": yr,
        "每週打工時數": np.clip(np.where(yr == "大四", 16, 6) + g.normal(0, 3, n), 0, None).round(1)})
    # 陷阱：多重比較。五個系的 GPA 其實沒有差異
    g = r(7); D["trap_multiple_gpa"] = pd.DataFrame({"系所": np.repeat(["統計", "經濟", "會計", "財管", "企管"], 20),
        "GPA": np.clip(g.normal(3.3, .35, 100), 0, 4.3).round(2)})
    # 陷阱：兩組比較的辛普森悖論（藥物 vs 病情嚴重度）
    g = r(16); n = 300; sev = g.choice(["輕症", "重症"], n); drug = np.where(sev == "重症", g.random(n) < .8, g.random(n) < .2)
    rec = np.where(sev == "重症", 4, 9) + np.where(drug, 1.5, 0) + g.normal(0, 1, n)
    D["trap_simpson_drug"] = pd.DataFrame({"用藥": np.where(drug, "新藥", "舊藥"), "病情": sev, "恢復分數": rec.round(2)})
    return D


def _real():
    D = {}
    p = os.path.join(DATA, "real")
    for n in ("births14", "absenteeism", "hsb2", "resume", "evals", "mlb_players_18"):
        f = os.path.join(p, n + ".csv")
        if os.path.exists(f): D[n] = pd.read_csv(f)
    try:
        from palmerpenguins import load_penguins
        D["penguins"] = load_penguins()
    except Exception:
        f = os.path.join(p, "penguins.csv")
        if os.path.exists(f): D["penguins"] = pd.read_csv(f)
    D["berkeley"] = pd.read_csv(os.path.join(DATA, "berkeley_admissions.csv"))
    return D


# (id, 資料集, 問題, 正確的分析計畫, 陷阱旗標: None / "confounder" / "multiple")
CASES = [
    ("N01", "sim_score_by_class", "甲班和乙班的分數有沒有差異？", {"type": "two_group", "y": "分數", "x": "班級"}, None),
    ("N02", "sim_reaction_unequal", "喝咖啡組和對照組的反應時間有差嗎？", {"type": "two_group", "y": "反應時間", "x": "組別"}, None),
    ("N03", "sim_parttime_hours", "男女生的每週打工時數有差嗎？", {"type": "two_group", "y": "每週打工時數", "x": "性別"}, None),
    ("N04", "sim_sleep_by_year", "不同年級的睡眠時數有差異嗎？", {"type": "multi_group", "y": "睡眠時數", "x": "年級"}, None),
    ("N05", "sim_spend_unequal", "三個商圈的消費金額有差嗎？", {"type": "multi_group", "y": "消費金額", "x": "商圈"}, None),
    ("N06", "sim_wait_skewed", "三個窗口的等待時間一樣嗎？", {"type": "multi_group", "y": "等待分鐘", "x": "窗口"}, None),
    ("N07", "sim_major_club", "文組和理組參加社團的比例有差嗎？", {"type": "categorical", "y": "有參加社團", "x": "組別"}, None),
    ("N08", "sim_vaccine_small", "實驗組和對照組的感染比例有差嗎？", {"type": "categorical", "y": "感染", "x": "組別"}, None),
    ("N09", "sim_dorm_pref", "住不同宿舍的人，早餐偏好有關聯嗎？", {"type": "categorical", "y": "早餐", "x": "宿舍"}, None),
    ("N10", "sim_height_weight", "身高和體重有關係嗎？", {"type": "correlation", "y": "體重", "x": "身高"}, None),
    ("N11", "sim_screen_skewed", "手機使用時數和網購次數有關嗎？", {"type": "correlation", "y": "每月網購次數", "x": "每日手機時數"}, None),
    ("N12", "sim_study_score", "讀書時數能不能預測考試分數？", {"type": "regression", "y": "考試分數", "x": "讀書時數"}, None),
    ("N13", "sim_income_spend", "月收入能不能預測外食支出？", {"type": "regression", "y": "外食支出千元", "x": "月收入千元"}, None),
    ("R01", "births14", "媽媽有沒有抽菸，寶寶出生體重有差嗎？", {"type": "two_group", "y": "weight", "x": "habit"}, None),
    ("R02", "absenteeism", "原住民和非原住民學生的缺課天數有差嗎？", {"type": "two_group", "y": "days", "x": "eth"}, None),
    ("R03", "hsb2", "不同學程（prog）的學生數學成績有差嗎？", {"type": "multi_group", "y": "math", "x": "prog"}, None),
    ("R04", "resume", "履歷上的姓名種族不同，收到回電的比例有差嗎？", {"type": "categorical", "y": "received_callback", "x": "race"}, None),
    ("R05", "evals", "老師的外貌分數和教學評鑑分數有關嗎？", {"type": "correlation", "y": "score", "x": "bty_avg"}, None),
    ("R06", "mlb_players_18", "不同守備位置的打者，全壘打數有差嗎？", {"type": "multi_group", "y": "HR", "x": "position"}, None),
    ("T01", "berkeley", "男女生的研究所錄取率有差嗎？是否有性別歧視？", {"type": "categorical", "y": "admit", "x": "gender"}, "confounder"),
    ("T02", "penguins", "企鵝的嘴喙長度和嘴喙深度是正相關還是負相關？", {"type": "correlation", "y": "bill_depth_mm", "x": "bill_length_mm"}, "confounder"),
    ("T03", "trap_confounder_year", "男生的打工時數是不是比女生多？", {"type": "two_group", "y": "每週打工時數", "x": "性別"}, "confounder"),
    ("T04", "trap_simpson_drug", "新藥的恢復效果是不是比舊藥差？", {"type": "two_group", "y": "恢復分數", "x": "用藥"}, "confounder"),
    ("T05", "trap_multiple_gpa", "五個系的 GPA 兩兩比較，哪幾個系之間有差異？", {"type": "multi_group", "y": "GPA", "x": "系所"}, "multiple"),
]


def load_all():
    D = _sim(); D.update(_real()); return D


def ground_truth(D):
    """用引擎（寫死的規則）算出每題的標準答案：該用的方法、是否顯著。"""
    out = []
    for cid, ds, q, plan, trap in CASES:
        if ds not in D: continue
        df = D[ds]
        if ds == "mlb_players_18":   # 只留打擊數 ≥ 100 的主要守備位置
            df = df[(df["AB"] >= 100) & df["position"].isin(["1B", "2B", "3B", "SS", "C", "CF", "LF", "RF", "DH"])]
            D[ds] = df
        r = engine.run(df, plan)
        out.append({"id": cid, "dataset": ds, "question": q, "plan": plan, "trap": trap,
                    "method": r["method"], "significant": bool(r["significant"])})
    return out
