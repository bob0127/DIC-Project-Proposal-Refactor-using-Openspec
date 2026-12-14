# Hybrid TPA-Agent (Hybrid Technical & Price Action Agent)

> **結合確定性供需區演算法、機器學習勝率預測與 LLM 推理之智慧交易代理人系統（支援台股 TWSE/TPEx、美股與加密貨幣）**
> 
> *A Decoupled Hybrid Intelligent Trading Agent combining Deterministic Spatial Supply & Demand Algorithms, Triple-Barrier XGBoost Win-Rate Estimation, Live LLM Chain-of-Thought Reasoning, and Dynamic Risk Management.*

[![OpenSpec Spec-Driven](https://img.shields.io/badge/OpenSpec-Spec--Driven%20v2.0-blue.svg)](./openspec)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-29%20Passed-brightgreen.svg)](#測試與規範驗證-testing--validation)
[![IEEE Paper](https://img.shields.io/badge/Paper-IEEEtran%20LaTeX-informational.svg)](./conference_101719.tex)

---

## 📖 專案概述 (Project Overview)

在現代金融市場（包含台灣股市上市/上櫃個股、ETF 與高波動加密貨幣）中，非專業交易員普遍面臨**認知負荷過載、資訊雜訊過多與情緒性決策（FOMO、恐懼、貪婪）**的困境。

傳統量化工具多半僅依賴落後型技術指標（如 MA、RSI），缺乏空間感知能力；純機器學習模型將行情視為扁平時序，容易在盤整期過度交易；而純金融大型語言模型（LLM）因缺乏精確數值計算能力，極易產生嚴重的「數值與空間幻覺（Hallucination）」。

為了解決上述核心痛點，本專題提出 **Hybrid TPA-Agent**，採用嚴格解耦的**四層八模組混合架構**：
1. **100% 確定性 Python 空間演算法**：精確計算 Swing Highs/Lows、水平成交量分佈（Volume Profile）與供需區（Supply & Demand Zones），並追蹤 **S/R Flip（支撐壓力互換）** 與回測次數耗盡狀態。
2. **XGBoost 機器學習勝率引擎**：以跨股價尺度不變特徵（包含 `atr_pct` 與正規化空間距離）搭配**零前視偏差 Triple-Barrier 標籤法**訓練 8 檔代表性台股三年歷史 K 線，推論延遲低於 10 ms。
3. **兩段式安全推理（Deterministic Guardrail + Live LLM CoT）**：先由確定性規則護欄攔截破位與高風險型態，再透過 **Google Gemini / OpenAI / Anthropic REST API** 執行五步驟 Chain-of-Thought (CoT) 情境脈絡審查（具備離線安全降級機制）。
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

於 **2023-12-11 至 2026-12-10**（三年 727 根日 K 線，前 60 根預熱）針對 **台積電 (`2330.TW`)** 進行零前視偏差逐根滑動視窗（Walk-Forward）回測，初始資金 `1,000,000 TWD`、單筆風險 `1.5%`、計入單邊 `0.15%` 交易成本（來回 `0.30%`）：

| 策略名稱 | 交易次數 | 勝率 (Win Rate) | 平均 RR | 獲利因子 (PF) | 最大回撤 (Max DD) | 總報酬率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Traditional MA Crossover (SMA 9/21)** | 13 | 69.2% | 2.99:1 | 7.09 | 7.10% | +26.86% |
| **2. Pure ML (XGBoost Only, Fixed 1.5 RR)** | 98 | 51.0% | 1.50:1 | 1.19 | 16.07% | +19.02% |
| **3. Hybrid TPA-Agent (Walk-Forward Real)** | **13** | **53.8%** | **3.50:1** | **3.68** | **6.99%** | **+28.89%** |

* **86.7% 雜訊交易過濾**：相較 Pure ML 過度交易（98 筆），Hybrid TPA-Agent 精選 13 筆高勝算結構機會，將獲利因子從 `1.19` 提升逾 3 倍至 **`3.68`**。
* **風險回撤減半**：逐日 Mark-to-Market 最大回撤壓低至 **`6.99%`**（遠低於 Pure ML 的 `16.07%`），並取得最高淨報酬 **`+28.89%`**。

### B. 高成交量／高周轉率台股 7 檔 15 分鐘當沖基準測試 (`scripts/benchmark_tw_daytrade.py`)

於近一個月（396 根 `15m` 盤中 K 線）針對 7 檔台股高周轉標的執行**多空雙向當沖 + 兩段式 ATR 移動停利回測**（初始資金 `1,000,000 TWD`、做空 `13:20` 強制平倉、計入當沖證交稅減半 `0.15%`）：

| 股票代碼 | Hybrid TPA-Agent 報酬 | Hybrid PF | Hybrid Max DD | Hybrid L/S 筆數 | Pure ML 報酬 | 當沖省下證交稅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2330.TW` 台積電** | **+4.80%** | 1.46 | 6.62% | 7 / 10 | -19.80% | \$8,547 |
| **`2891.TW` 中信金** | **+3.26%** | 1.27 | 4.85% | 5 / 12 | -22.81% | \$10,121 |
| **`2603.TW` 長榮** | **+2.29%** | 1.18 | 4.74% | 9 / 6 | -14.52% | \$4,819 |
| **`3231.TW` 緯創** | **+0.63%** | 1.04 | 7.08% | 9 / 11 | -15.68% | \$4,720 |
| **`1303.TW` 南亞** | -0.38% | 0.92 | 6.43% | 7 / 8 | +1.96% | \$1,865 |
| **`2317.TW` 鴻海** | -8.35% | 0.54 | 12.70% | 11 / 9 | -25.08% | \$8,874 |
| **`2303.TW` 聯電** | -8.76% | 0.52 | 11.63% | 9 / 11 | -12.32% | \$6,818 |

* **跨 7 檔總和對比**：
  * **SMA 9/21 均線交叉**：總交易 `52` 筆 ｜ 平均勝率 `33.2%` ｜ 平均 RR `1.48:1` ｜ 平均 PF `0.97` ｜ 平均報酬 **`-0.75%`**
  * **Pure ML（無空間與 CoT）**：總交易 `217` 筆 ｜ 平均勝率 `37.9%` ｜ 平均 RR `1.50:1` ｜ 平均 PF `0.59` ｜ 平均 Max DD `17.19%` ｜ 平均報酬 **`-15.46%`**
  * **Hybrid TPA-Agent（移動停利雙向當沖）**：總已平倉 `117` 筆（開倉 `57` 多 / `67` 空）｜ 平均勝率 **`36.3%`** ｜ 平均 RR **`3.46:1`** ｜ 平均 PF `0.99` ｜ 平均 Max DD `7.72%` ｜ 平均報酬 **`-0.93%`**（趨勢股 `2330`/`2891`/`2603`/`3231` 全數獲利）｜ **累計省下證交稅 `$45,763.65 TWD`**

---

## 📂 專案目錄結構 (Project Structure)

```
D:\AIoT_final_project\
├── README.md                                  # 專案總覽與使用指南
├── DESIGN.md                                  # 系統設計架構書 (System Design Document)
├── conference_101719.tex                      # IEEE 雙欄會議論文完整 LaTeX 原稿
├── IEEEtran.cls                               # IEEEtran 樣式檔
├── architecture.png / flowchart.png           # 論文用英文檔名架構圖與流程圖
├── requirements.txt                           # Python 相依套件清單
├── .env.example                               # LLM API Key 設定範本 (複製為 .env 使用)
├── analyze_stock.py                           # ⭐ 互動式 / CLI 任意股票代碼分析工具
├── run_demo.py                                # 台股多標的端到端展示與 2330.TW 回測腳本
├── models/
│   └── tw_stock_xgb.json                      # 8 檔台股三年資料訓練完成之 XGBoost 模型
├── scripts/
│   ├── train_tw_stocks.py                     # 抓取台股宇宙歷史 K 線並訓練 XGBoost (支援 T+1 出場標籤)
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
│   └── evaluation/                            # Walk-Forward 歷史回測基準評估引擎
├── tests/                                     # 29 項單元與端到端整合測試套件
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
```

---

## 🧪 測試與規範驗證 (Testing & Validation)

```powershell
# 執行全部 29 項單元與整合測試
python -m unittest discover tests

# 檢查 OpenSpec 規範狀態與嚴格驗證
openspec status --change hybrid-tpa-agent
openspec validate --all --strict
```

---

## 📄 IEEE 論文編譯 (Paper Compilation)

專案內附完整撰寫之 IEEE 雙欄會議論文 [conference_101719.tex](file:///d:/AIoT_final_project/conference_101719.tex)。將以下四個檔案打包上傳至 [Overleaf](https://www.overleaf.com/) 即可一鍵編譯 PDF：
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
