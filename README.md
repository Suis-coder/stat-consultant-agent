---
title: 統計分析顧問 Agent
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-sa-4.0
---

# 統計分析顧問 Agent

**114304039 統計二 蘇翊瑄**｜生成式 AI 期末專案

會查課本、會檢查假設、會懷疑自己的資料分析助手。丟進一份資料和一個問題，Agent 會：

1. **理解問題**：判斷是兩組比較、多組比較、類別關聯、相關，還是迴歸
2. **查課本**：從兩本開放授權統計課本（1,589 段）找出適用的方法與前提假設
3. **檢查假設**：常態性、變異數同質、期望次數、殘差
4. **換方法** ↩：假設沒過 → 原方法結果被規則封鎖 → 換方法並回頭查新方法的課本依據
5. **審查** ↩：用其他類別變數分層重跑，發現辛普森悖論或混淆變數 → 重新規劃
6. **產出報告**：圖表、檢定結果、白話結論、課本出處

## 檔案
| 檔案 | 內容 |
|---|---|
| `stat_consultant_agent.ipynb` | Colab 筆記本：建資料庫、示範、比較實驗、部署 |
| `app.py` | 網頁介面（Gradio） |
| `statagent/engine.py` | 統計引擎：假設檢查與換方法規則 |
| `statagent/rules.py` | 規則審查：混淆變數、多重比較、出處、因果用語 |
| `statagent/agent.py` | Agent 主迴圈（Groq tool calling） |
| `statagent/kb.py` | 課本向量資料庫（multilingual-e5-base＋FAISS） |
| `statagent/report.py` | HTML 報告 |
| `statagent/cases.py`、`evaluate.py` | 24 題測試題與三版本比較實驗 |

## 資料與授權
- 課本：OpenIntro Statistics 4e（Diez, Çetinkaya-Rundel, Barr，CC BY-SA 3.0）；Learning Statistics with R（Navarro，CC BY-SA 4.0）
- 資料：OpenIntro 資料集（births14、absenteeism、hsb2、resume、evals、mlb_players_18）、Palmer Penguins（CC0）、UC Berkeley 1973 研究所錄取資料（Bickel et al., 1975）
