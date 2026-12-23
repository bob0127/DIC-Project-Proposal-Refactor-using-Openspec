# Hybrid TPA-Agent (Hybrid Technical & Price Action Agent)

> **結合確定性供需區演算法、機器學習勝率預測與 LLM 推理之智慧交易代理人系統（支援台股 TWSE/TPEx、美股與加密貨幣）**
> 
> *A Decoupled Hybrid Intelligent Trading Agent combining Deterministic Spatial Supply & Demand Algorithms, Triple-Barrier XGBoost Win-Rate Estimation, Live LLM Chain-of-Thought Reasoning, and Dynamic Risk Management.*

[![OpenSpec Spec-Driven](https://img.shields.io/badge/OpenSpec-Spec--Driven%20v2.0-blue.svg)](./openspec)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-39%20Passed-brightgreen.svg)](#測試與規範驗證-testing--validation)
[![IEEE Paper](https://img.shields.io/badge/Paper-IEEEtran%20LaTeX-informational.svg)](./Hybrid_TPA_Agent.tex)

---

## 📖 專案概述 (Project Overview)

在現代金融市場（包含台灣股市上市/上櫃個股、ETF 與高波動加密貨幣）中，非專業交易員普遍面臨**認知負荷過載、資訊雜訊過多與情緒性決策（FOMO、恐懼、貪婪）**的困境。

傳統量化工具多半僅依賴落後型技術指標（如 MA、RSI），缺乏空間感知能力；純機器學習模型將行情視為扁平時序，容易在盤整期過度交易；而純金融大型語言模型（LLM）因缺乏精確數值計算能力，極易產生嚴重的「數值與空間幻覺（Hallucination）」。

為了解決上述核心痛點，本專題提出 **Hybrid TPA-Agent**，採用嚴格解耦的**四層八模組混合架構**：
1. **100% 確定性 Python 空間演算法**：精確計算 Swing Highs/Lows、水平成交量分佈（Volume Profile）、供需區（Supply & Demand Zones）與動態均線位階（`SMA20` / `SMA60`），並追蹤 **S/R Flip（支撐壓力互換）** 與回測次數耗盡狀態。
2. **XGBoost 機器學習勝率引擎**：以跨股價尺度不變特徵（包含 `atr_pct` 與正規化空間距離）搭配**零前視偏差 Triple-Barrier 標籤法**訓練 8 檔代表性台股三年歷史 K 線，推論延遲低於 10 ms。
3. **兩段式安全推理（Deterministic Guardrail + Live LLM CoT）**：先由確定性規則護欄攔截破位、高風險型態與 **`SMA20/60` 逆勢多空排列**，再透過 **Google Gemini / OpenAI / Anthropic REST API** 執行五步驟 Chain-of-Thought (CoT) 情境脈絡審查（具備離線安全降級機制）。
4. **動態風控、多空雙向當沖與兩段式移動停利**：支援做多（`LONG`）與供給區做空（`SHORT`），採用**兩段式 ATR 移動停利**（獲利達 `1.0R` 鎖定保本、達 `1.5R` 啟動 `1.2x ATR` 移動追蹤），並內建**空單 `13:20` 強制平倉**、**多單續漲留倉評估（`HOLD_OVERNIGHT` vs `CLOSE_INTRADAY`）**、**台股當沖證交稅減半試算（`0.15%` vs `0.30%`）**，嚴格把關非對稱風報比（$RR \ge 2.0$）與單筆資金風險上限（$\le 2.0\%$），並**無論是否核准進場皆會給出最佳理想進場價格（Ideal Entry Price）**。

---

## 🏛️ 系統架構 (System Architecture)

系統採用四層式分塊架構（Tiered Block Architecture），共包含八大核心子模組：

![架構圖](./architecture.png)

```
[Layer 1: Input & Data Layer (輸入與資料層)]
  ├── [1.1] User Preference Block (交易標的、週期、風險承受度、資金比例)
  └── [1.2] Data Ingestion Engine (yfinance 台股/美股 + Binance 加密貨幣 + 本地快取 + Volume Profile)
         │
         ▼
[Layer 2: Core Analytical Engines (核心運算引擎層)]
  ├── [2.1] Deterministic Price Action & S&D Zone Engine (Swing 點位、供需區、S/R Flip 狀態機)
  └── [2.2] Machine Learning Win-Rate Engine (13 維尺度不變空間特徵 + XGBoost 勝率預測)
         │
         ▼
[Layer 3: LLM Reasoning & Domain Knowledge Layer (推理與知識層)]
  ├── [3.1] Domain Knowledge Base (價格行為學五大公理、防幻覺 JSON 系統提示詞)
  └── [3.2] Planner & Reasoning Agent (確定性異常護欄 + Gemini/OpenAI/Claude CoT 推理)
         │
         ▼
[Layer 4: Risk Management & Output Layer (風控與輸出層)]
  ├── [4.1] Decision & Risk Management Engine (動態 ATR 停損、對向停利、RR >= 2.0 與倉位控管)
  └── [4.2] Structured Report Interface (結構化 JSON 與 Markdown 交易決策報告)
```

---

## 🔄 核心運作流程 (Execution Workflow)

![流程圖](./flowchart.png)

1. **行情擷取與清洗**：輸入台股代碼（如 `2330`、`0050`、`2603`、`6488`）或加密貨幣（`BTCUSDT`），自動辨識上市 `.TW` / 上櫃 `.TWO` 並清洗 K 線數據。
2. **空間幾何分析**：確定性演算法標記 Swing 極值與供需區塊，動態更新 S/R Flip 與回測耗盡狀態。
3. **空間特徵與勝率預測**：萃取 RSI、$\text{ATR}_{\%}$、Volume Z-Score、Pinbar 上下影線比與距離供需區 ATR 倍數，由 XGBoost 推論反彈機率。
4. **安全護欄與 LLM CoT 審查**：先經過硬規則異常檢查（破位、上方長上影線拋壓、區塊耗盡、勝率不足），通過後呼叫 Live LLM 進行 5 步驟結構與陷阱審查。
5. **動態風控、理想進場價與報告輸出**：校驗 $RR \ge 2.0$ 與部位規模上限（預設 1.5%、上限 2.0%），同時計算最佳回測掛單價（`ideal_entry_price`、`ideal_stop_loss`、`ideal_take_profit`、`ideal_risk_reward_ratio`），輸出 `APPROVED` 或 `WAIT/NO_TRADE` 決策簡報供 Human-in-the-Loop (HITL) 確認。

---

## 📊 實證回測成果 (Real TWSE Walk-Forward Benchmark)

於 **2023-12-15 至 2026-12-15**（三年 726 根日 K 線，前 60 根預熱）針對 **台積電 (`2330.TW`)** 進行零前視偏差逐根滑動視窗（Walk-Forward）回測，初始資金 `1,000,000 TWD`、單筆風險 `1.5%`、計入單邊 `0.15%` 交易成本（來回 `0.30%`）：

| 策略名稱 | 交易次數 | 勝率 (Win Rate) | 平均 RR | 獲利因子 (PF) | 最大回撤 (Max DD) | 總報酬率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Traditional MA Crossover (SMA 9/21)** | 13 | 69.2% | 2.99:1 | 5.42 | 7.10% | +25.51% |
| **2. Pure ML (XGBoost Only, Fixed 1.5 RR)** | 97 | 50.5% | 1.50:1 | 1.17 | 16.07% | +16.60% |
| **3. Hybrid TPA-Agent (Walk-Forward Real)** | **32** | **50.0%** | **3.51:1** | **2.53** | **8.73%** | **+33.76%** |

* **67.0% 雜訊交易過濾**：相較 Pure ML 過度交易（97 筆），Hybrid TPA-Agent 精選 32 筆高勝算結構機會（`30` 多 / `3` 空，含雙向 `AUTO` 與兩段式移動停利），將獲利因子從 `1.17` 提升逾 2 倍至 **`2.53`**。
* **風險回撤近減半**：逐日 Mark-to-Market 最大回撤壓低至 **`8.73%`**（遠低於 Pure ML 的 `16.07%`），並取得最高淨報酬 **`+33.76%`**（純做多 `LONG` 對照為 `30` 筆、PF `2.61`、Max DD `6.38%`、報酬 `+30.07%`）。

### B. 高成交量／高周轉率台股 7 檔 15 分鐘當沖基準測試 (`scripts/benchmark_tw_daytrade.py`)

於近一個月（396 根 `15m` 盤中 K 線）針對 7 檔台股高周轉標的執行**多空雙向當沖 + 兩段式 ATR 移動停利 + `SMA20/60` 多空排列濾網 + 盤中時段濾網（跳過 `09:00` 與 `11:00–12:30` 開新倉）回測**（初始資金 `1,000,000 TWD`、做空 `13:20` 強制平倉、計入當沖證交稅減半 `0.15%`）：

| 股票代碼 | Hybrid TPA-Agent 報酬 | Hybrid PF | Hybrid Max DD | Hybrid L/S 筆數 | Pure ML 報酬 | 當沖省下證交稅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2891.TW` 中信金** | **+9.75%** | 3.34 | 2.75% | 0 / 14 | -22.81% | \$6,378 |
| **`2303.TW` 聯電** | **+9.71%** | 2.26 | 3.65% | 2 / 9 | -12.32% | \$1,741 |
| **`2330.TW` 台積電** | **+7.17%** | 1.83 | 4.43% | 4 / 10 | -17.53% | \$7,652 |
| **`2603.TW` 長榮** | **+1.43%** | 1.11 | 6.63% | 6 / 5 | -14.52% | \$3,011 |
| **`1303.TW` 南亞** | **+0.51%** | 1.10 | 2.12% | 3 / 4 | +1.96% | \$641 |
| **`3231.TW` 緯創** | -7.94% | 0.05 | 8.09% | 1 / 7 | -15.68% | \$0 |
| **`2317.TW` 鴻海** | -8.77% | 0.36 | 11.70% | 5 / 9 | -25.08% | \$7,222 |

* **跨 7 檔總和對比（套用 `SMA20/60` + 盤中時段濾網後）**：
  * **SMA 9/21 均線交叉**：總交易 `52` 筆 ｜ 平均勝率 `33.2%` ｜ 平均 RR `1.48:1` ｜ 平均 PF `0.87` ｜ 平均 Max DD `2.76%` ｜ 平均報酬 **`-0.81%`**（Sum `-5.67%`）
  * **Pure ML（無空間與 CoT）**：總交易 `217` 筆 ｜ 平均勝率 `38.4%` ｜ 平均 RR `1.50:1` ｜ 平均 PF `0.60` ｜ 平均 Max DD `17.56%` ｜ 平均報酬 **`-15.14%`**（Sum `-105.98%`）
  * **Hybrid TPA-Agent（移動停利 + `SMA20/60` + 時段濾網）**：總已平倉 **`73`** 筆（開倉 `21` 多 / `58` 空）｜ 平均勝率 **`38.6%`** ｜ 平均 RR **`3.54:1`** ｜ 平均 PF **`1.44`** ｜ 平均 Max DD **`5.62%`** ｜ 平均報酬 **`+1.69%`**（Sum **`+11.86%`**，7 檔中 5 檔獲利）｜ **累計省下證交稅 `$26,644.26 TWD`**
* **12 檔擴大消融測試（原 7 檔 + `1802 / 2409 / 3481 / 1815 / 3105`）**：加入 `tod_no_0900_no_mid` 後，12 檔總交易 `131 -> 111` 筆、平均 PF `1.40 -> 1.51`、平均 Max DD `6.07% -> 5.24%`、平均報酬 **`+0.20% -> +1.22%`**（Sum **`+2.45% -> +14.65%`**，正報酬 `5/12 -> 6/12`），原 7 檔與新 5 檔兩組同步改善。

### C. 30 檔高周轉率台股 15m XGBoost 目標對齊實驗 (`scripts/train_tw_*_15m*.py`)

抓取 30 檔高周轉率台股近 **60 天 15m K 線（31,812 根）**，以時間序前 75% 訓練、後 25% 樣本外（`2026-11-30` → `2026-12-18`）驗證不同標記與訓練目標：

| 模型檔案 | 訓練規則 / 目標 | OOS AUC | Pure ML 報酬 | Hybrid 門檻 | Hybrid 勝率 | Hybrid DD | 30 檔總報酬 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tw_stock_xgb.json`（預設）** | 8 檔 3 年 `1d` | `0.5470` | `-293.31%` | `0.58` | **`42.1%`** | `5.72%` | **`+57.65%`** |
| `tw_15m_matched_xgb.json` | 30 檔 `15m`（同 `1d` 結構） | `0.5403` | — | — | — | — | *(最高 `0.513`)* |
| **`tw_daytrade_15m_xgb.json`** | 30 檔 `15m` 當沖 (`13:15` + 成本) | `0.6100` | **`+20.00%`** (`0.42`) | `0.42` | `39.5%` | `2.38%` | `+11.63%` |
| `tw_hybrid_15m_xgb.json` | Hybrid 雙向+移動停利+可留倉 (二元) | `0.5710` | — | `0.35` | `37.3%` | `5.03%` | `+35.75%` |
| `tw_hybrid_15m_bigr_xgb.json` | Hybrid，`net_r >= +1.0R` | **`0.6139`** | — | `0.13` | `37.4%` | `5.56%` | `-2.05%` |
| **`tw_hybrid_15m_rweighted_xgb.json`** | Hybrid，依 `\|R\|` 加權 | `0.5562` | — | `0.39` | `40.8%` | **`5.32%`** | **`+45.45%`** |

* **純模型（Pure ML）**：`tw_daytrade_15m_xgb.json`（`thr=0.42`）由舊日線模型的 **`-293.31%`** 逆轉為 **`+20.00%`**（勝率 `55.5%`、回撤 `4.25%`）。
* **Hybrid TPA-Agent**：改用 `R-Weighted` 加權修正了二元勝率分類的報酬排序反轉，總報酬由 `+35.75%` 提升至 **`+45.45%`**（回撤 **`5.32%`** 優於舊日線 `5.72%`）；但因 Yahoo Finance 15m 僅有 60 天上限，暫保留 3 年日線模型 `tw_stock_xgb.json`（`+57.65%`）為 Hybrid 預設。

---

## 📂 專案目錄結構 (Project Structure)

```
D:\AIoT_final_project\
├── README.md                                  # 專案總覽與使用指南
├── DESIGN.md                                  # 系統設計架構書 (System Design Document)
├── Hybrid_TPA_Agent.tex                       # IEEE 雙欄會議論文完整 LaTeX 原稿
├── IEEEtran.cls                               # IEEEtran 樣式檔
├── architecture.png / flowchart.png           # 論文用英文檔名架構圖與流程圖
├── requirements.txt                           # Python 相依套件清單
├── .env.example                               # LLM API Key 設定範本 (複製為 .env 使用)
├── analyze_stock.py                           # ⭐ 互動式 / CLI 任意股票代碼分析工具
├── run_bot.py                                 # ⭐ 台股自動通知 / 模擬下單機器人 CLI (Discord Webhook)
├── run_demo.py                                # 台股多標的端到端展示與 2330.TW 回測腳本
├── models/
│   ├── tw_stock_xgb.json                      # 8 檔台股三年日線訓練之預設 XGBoost 模型
│   ├── tw_daytrade_15m_xgb.json               # 30 檔 15m 當沖 XGBoost 模型 (Pure ML 最佳)
│   ├── tw_15m_matched_xgb.json                # 30 檔 15m 對照模型 (與 1d 同結構/超參)
│   ├── tw_hybrid_15m_xgb.json                 # 30 檔 15m Hybrid 二元勝率模型
│   ├── tw_hybrid_15m_bigr_xgb.json            # 30 檔 15m Hybrid Big-R (>=+1.0R) 模型
│   └── tw_hybrid_15m_rweighted_xgb.json       # 30 檔 15m Hybrid R-Weighted 加權模型
├── scripts/
│   ├── train_tw_stocks.py                     # 抓取台股宇宙歷史日線並訓練 XGBoost
│   ├── train_tw_daytrade_15m.py               # 抓取 30 檔 60 天 15m K 線並訓練當沖 XGBoost
│   ├── train_tw_15m_matched.py                # 以原 1d 同結構訓練 15m 對照模型
│   ├── train_tw_hybrid_15m.py                 # Hybrid 對齊（供需區+移動停利+雙向+留倉）15m 訓練
│   ├── train_tw_hybrid_15m_bigr.py            # Big-R 與 R-Weighted 15m Hybrid 訓練與回測對決
│   ├── benchmark_tw_daytrade.py               # 7 檔高周轉台股 15m 多空雙向當沖回測對比腳本
│   └── test_llm_connection.py                 # 測試 Gemini / OpenAI / Anthropic API 連線
├── src/
│   ├── pipeline.py                            # 全系統四層管線總管 (HybridTPAAgentPipeline)
│   ├── data/                                  # [Layer 1] yfinance/Binance 資料擷取 & Volume Profile
│   ├── engine/                                # [Layer 2.1] 確定性 Swing 點位與 S&D 供需區引擎
│   ├── ml/                                    # [Layer 2.2] 空間特徵萃取、Triple-Barrier 建構 & XGBoost
│   ├── agent/                                 # [Layer 3] 價格行為知識庫、LLM REST 客戶端 & CoT 推理
│   ├── risk/                                  # [Layer 4.1] 動態 ATR 停損停利與倉位管理
│   ├── report/                                # [Layer 4.2] 結構化 JSON & Markdown 決策報告介面
│   ├── evaluation/                            # Walk-Forward 歷史回測基準評估引擎
│   └── execution/                             # [Exec] Broker 抽象層、PaperBroker、DiscordNotifier & 排程機器人
├── tests/                                     # 39 項單元與端到端整合測試套件
└── openspec/                                  # OpenSpec 規範驅動開發 (Spec-Driven) 文件與規格
```

---

## 🚀 快速開始 (Quick Start)

### 1. 環境與套件安裝
需求：Python 3.10+
```powershell
pip install -r requirements.txt
```

### 2. 設定真實 LLM API（選填，支援無 Key 離線安全降級）
將 `.env.example` 複製為 `.env` 並填入任一組 API Key（已加入 `.gitignore` 防止外洩）：
```powershell
Copy-Item .env.example .env
```
支援供應商：
- **Google Gemini**：填入 `GEMINI_API_KEY`（預設模型 `gemini-3.8-flash`，亦支援 `gemini-3.5-flash-lite`）
- **OpenAI / 相容端點**：填入 `OPENAI_API_KEY`（選填 `OPENAI_BASE_URL` 支援 DeepSeek / Groq / Ollama）
- **Anthropic Claude**：填入 `ANTHROPIC_API_KEY`

測試 API 連線：
```powershell
python -m scripts.test_llm_connection
```

### 3. 分析任意股票代碼（互動式 / CLI）
支援輸入台股 4～6 碼數字（自動辨識上市 `.TW` 與上櫃 `.TWO`）、美股或加密貨幣：
```powershell
# 互動式模式（依序輸入代碼、週期與是否回測）
python analyze_stock.py

# 命令列模式：分析台積電 (2330)、長榮 (2603) + 跑歷史回測
python analyze_stock.py 2330
python analyze_stock.py 2603 --timeframe 1d --backtest

# 台股 15m 多空雙向當沖回測與放空分析 (13:20 強制平倉 + 證交稅減半)
python analyze_stock.py 1303 -t 15m --backtest --day-trade
python analyze_stock.py 1303 -t 15m --direction short

# 執行 7 檔高周轉台股 15m 多空雙向當沖總和比較
python -m scripts.benchmark_tw_daytrade

# 分析 ETF / 小時線 / 美股 / 加密貨幣
python analyze_stock.py 00878 -t 1d -w 0.58
python analyze_stock.py 2317 -t 1h -c 500000
python analyze_stock.py NVDA --capital 10000
python analyze_stock.py BTCUSDT -t 1h
```

### 4. 執行完整演示與重新訓練台股模型
```powershell
# 執行台股展示與 2330.TW 三年 Walk-Forward 基準對比
python run_demo.py

# 重新抓取 8 檔台股三年最新日線並訓練 XGBoost (models/tw_stock_xgb.json)
python -m scripts.train_tw_stocks

# 抓取 30 檔高周轉率台股 60 天 15m K 線並訓練當沖 / Hybrid R-Weighted XGBoost
python -m scripts.train_tw_daytrade_15m --period 60d
python -u -m scripts.train_tw_hybrid_15m_bigr
```

### 5. 台股自動通知與模擬下單機器人 (`run_bot.py` + Discord Webhook)
在 `.env` 設定 `DISCORD_WEBHOOK_URL`（參考 `.env.example`），即可啟用 `notify`（僅推播）或 `paper`（SQLite 模擬帳戶 + 兩段式移動停利 + 當沖稅費 + `13:20` 空單強制平倉 + 熔斷保護）模式，並預留 `ShioajiBrokerStub` 供未來串接永豐金真實 API：
```powershell
# 測試 Discord Webhook 連線
python run_bot.py --test-discord

# 單次掃描：僅通知 / 模擬下單
python run_bot.py --mode notify --symbols 2330,2317,2603 --once
python run_bot.py --mode paper --symbols 2330,2317,2603,2891,2303 --once

# 台股盤中 (09:00–13:30 Asia/Taipei) 每 15 分鐘持續監控，收盤後推送每日摘要
python run_bot.py --mode paper --interval 900 --loop

# 查詢模擬帳戶餘額、損益與未平倉部位
python run_bot.py --status
```

---

## 🧪 測試與規範驗證 (Testing & Validation)

```powershell
# 執行全部 39 項單元與整合測試
python -m unittest discover tests

# 檢查 OpenSpec 規範狀態與嚴格驗證
openspec status --change hybrid-tpa-agent
openspec validate --all --strict
```

---

## 📄 IEEE 論文編譯 (Paper Compilation)

專案內附完整撰寫之 IEEE 雙欄會議論文 [Hybrid_TPA_Agent.tex](file:///d:/AIoT_final_project/Hybrid_TPA_Agent.tex)。將以下四個檔案打包上傳至 [Overleaf](https://www.overleaf.com/) 即可一鍵編譯 PDF：
- `Hybrid_TPA_Agent.tex`
- `IEEEtran.cls`
- `architecture.png`
- `flowchart.png`

---

## 🛡️ 工程決策與安全降級 (Engineering Safeguards)

| 異常情境 | 觸發條件 | 降級防護策略 |
| :--- | :--- | :--- |
| **結構性破位與矛盾** | 收破需求區下緣、上影線 $>45\%$、回測 $>3$ 次 | **確定性護欄 (`rule_guardrail`)**：不呼叫也不允許 LLM 批准，強制駁回。 |
| **LLM 離線或逾時** | 未設定金鑰、API 斷線或回傳異常 | **優雅降級 (`rule_fallback`)**：自動切換回確定性五步驟 CoT 推理，管線不中斷。 |
| **行情斷網備援** | Yahoo Finance / Binance API 無法連線 | 自動載入 `data/cache/` 真實歷史快取（或離線合成數據）。 |
| **部位風險鎖定** | 任何獲批交易設定 | 單筆最大虧損嚴格鎖定於本金 $\le 2.0\%$（預設 $1.5\%$）且 $RR \ge 2.0$。 |

---

## 📜 授權條款 (License)

本專案採用 [MIT License](LICENSE) 授權。
