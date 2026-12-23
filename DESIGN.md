# Hybrid TPA-Agent - System Design Document (系統設計文件)

> **文件版本 (Version)**：`v1.7.0`  
> **最後更新 (Last Updated)**：`2026-12-19`  
> **開發規範 (Methodology)**：OpenSpec Spec-Driven Development (`v2.0.0`)

本文件詳細記錄 **Hybrid TPA-Agent (混合型技術與價格行為交易代理人系統)** 的架構設計、模組實作映射、資料流、核心演算法、資料契約、工程權衡與完整版本演進紀錄。

---

## 1. System Overview (系統概述)

本系統旨在結合**「100% 確定性演算法（空間結構辨識）」**、**「機器學習（勝率與機率預測）」**與**「大型語言模型（情境脈絡推理與動態風控）」**，為非專業交易員提供兼具數學嚴謹性、統計勝率支撐與高度可解釋性的交易決策設定（Actionable Trading Setups）。

系統現已支援**台灣股市上市/上櫃個股與 ETF（`.TW` / `.TWO`，如 `2330.TW`、`0050.TW`、`2603.TW`、`6488.TWO`）**、美股及加密貨幣（`BTCUSDT`）。

---

## 2. System Architecture (四層式分塊架構與實作映射)

系統採用嚴格解耦的四層式架構（Tiered Block Architecture），共包含八大核心子模組：

```
[Layer 1: Input & Data Layer (輸入與資料層)]
  ├── [1.1] User Preference Block (交易標的自動正規化、週期、資金與風險比例)
  └── [1.2] Data Ingestion Engine (yfinance 台股/美股 + Binance + CSV 快取 + Volume Profile)
         │
         ▼
[Layer 2: Core Analytical Engines (核心運算引擎層)]
  ├── [2.1] Deterministic Price Action & S&D Zone Engine (Swing 極值、供需區、S/R Flip 狀態機)
  └── [2.2] Machine Learning Win-Rate Engine (13 維尺度不變空間特徵 + Triple-Barrier XGBoost)
         │
         ▼
[Layer 3: LLM Reasoning & Domain Knowledge Layer (推理與知識層)]
  ├── [3.1] Domain Knowledge Base (價格行為五大公理、防幻覺 JSON 提示詞範本)
  └── [3.2] Planner & Reasoning Agent (確定性護欄 rule_guardrail + Live LLM CoT + 離線降級)
         │
         ▼
[Layer 4: Risk Management & Output Layer (風控與輸出層)]
  ├── [4.1] Decision & Risk Management Engine (動態 ATR 停損、對向停利、RR >= 2.0 與倉位控管)
  └── [4.2] Structured Report Interface (Pydantic JSON 契約與 Markdown 決策簡報)
```

### 八大子模組實作對照表 (Module-to-Code Mapping)

| 模組編號 | 模組名稱 | 對應程式碼路徑 | 核心類別與職責 |
| :--- | :--- | :--- | :--- |
| **[1.1]** | User Preference Block | `analyze_stock.py`, `src/pipeline.py` | 接收標的代碼（自動補齊 `.TW`/`.TWO`）、週期（`1d`/`1h`/`15m`）、總資金與單筆風險上限（預設 1.5%、上限 2.0%）。 |
| **[1.2]** | Data Ingestion Engine | `src/data/data_ingestion.py`<br>`src/data/volume_profile.py` | `DataIngestionEngine`（yfinance/Binance 擷取、異常清洗、本地快取備援）；`VolumeProfileEngine`（POC、VAH/VAL、HVN/LVN）。 |
| **[2.1]** | Deterministic S&D Zone Engine | `src/engine/zone_engine.py`<br>`src/engine/models.py` | `ZoneEngine` 標記滾動 Swing High/Low、Base-to-Impulse 供需區、回測計數耗盡（`EXHAUSTED`）、`S/R Flip` 狀態轉換與動態均線位階（`SMA20` / `SMA60`）。 |
| **[2.2]** | ML Win-Rate Engine | `src/ml/feature_extractor.py`<br>`src/ml/dataset_builder.py`<br>`src/ml/win_rate_model.py` | 萃取 13 維尺度不變特徵（含 `atr_pct` 與 ATR 正規化距離）；`HistoricalDatasetBuilder` 執行無前視偏差 Triple-Barrier 標註（支援 `exit_next_day` 隔日強制出場）；`WinRateClassifier` 支援多空對稱勝率推論（`predict_win_rate` / `predict_short_win_rate`）。 |
| **[3.1]** | Domain Knowledge Base | `src/agent/knowledge_base.py` | `PriceActionKnowledgeBase` 封裝 S/R Flip、ChoCh、Pinbar 吸收、Liquidity Sweep 公理與防幻覺系統提示詞。 |
| **[3.2]** | Planner & Reasoning Agent | `src/agent/reasoning_agent.py`<br>`src/agent/llm_client.py` | 兩段式推理：支援 `LONG` 與 `SHORT` 雙向安全護欄（`check_anomaly_conflicts` / `check_short_anomaly_conflicts`）及 **`SMA20/60` 多空排列濾網**（`LONG` 阻擋 `SMA20 < SMA60`、`SHORT` 阻擋 `SMA20 > SMA60`），通過後透過 `LLMClient` 呼叫 Gemini / OpenAI / Anthropic REST API 執行 5 步驟 CoT（異常時優雅降級）。 |
| **[4.1]** | Decision & Risk Engine | `src/risk/risk_engine.py` | `RiskManagementEngine` 支援 `evaluate_long_setup` 與 `evaluate_short_setup`（做空 `13:20` 強制平倉）、兩段式 ATR 移動停利（`update_trailing_stop`：1.0R 保本 + 1.5R 啟動 1.2x ATR 移動追蹤）、多單續漲留倉評估（`evaluate_long_continuation`）、理想進場價計算與當沖證交稅減半試算（`calculate_tw_fees`）。 |
| **[4.2]** | Structured Report Interface | `src/report/report_interface.py` | `ReportInterface` 合成 `StructuredDecisionReport`（含 `reasoning_mode`、`dynamic_sr` `SMA20`/`SMA60` 狀態、`overnight_hold_advice`、`force_close_rule`、稅費減半試算與 Markdown 簡報）。 |
| **[Eval]** | Walk-Forward Backtester | `src/evaluation/backtester.py` | `BacktestBenchmark` 逐根無前視偏差回測（支援 `day_trade_mode` 多空雙向當沖、`13:20` 空單強制平倉、`use_tod_filter` 盤中時段濾網跳過 `09:00` 與 `11:00–12:30` 開新倉、以及節省稅金統計），對比 SMA 9/21、Pure ML 與 Hybrid TPA-Agent。 |
| **[Exec]** | Execution & Notification Bot | `src/execution/`<br>`run_bot.py` | 統一執行介面 `BrokerInterface`（`notify` / `paper` / `live` 三模式切換）；`PaperBroker` 以 SQLite 持久化模擬帳戶、重用 `RiskManagementEngine` 處理兩段式 ATR 移動停利、當沖/留倉稅費與 `13:20` 空單強制平倉及熔斷上限；`DiscordNotifier` 發送 Embed 推播；`ShioajiBrokerStub` 預留未來永豐金台股 API 實盤串接。 |

---

## 3. Data Flow & Core Algorithm (資料流與核心演算法)

### 3.1 系統運作資料流 (Execution Flow)
1. **Trigger & Ingestion**：依輸入代碼自動路由至 Yahoo Finance（台股/美股）或 Binance API（加密貨幣），清洗缺值與不合理高低點並保留快取。
2. **Deterministic Geometry**：`ZoneEngine` 以滾動窗口計算 Swing 極值、Base-to-Impulse 供需區與 `SMA20`/`SMA60` 動態均線位階，同步追蹤 S/R Flip 與耗盡狀態。
3. **Feature Extraction & ML Inference**：`FeatureExtractor` 萃取尺度不變特徵向量 $\mathbf{x}$（$\text{ATR}_{\%}$、RSI、Volume Z-Score、Pinbar 上下影線比與距離最近供需區 ATR 倍數），`WinRateClassifier` 於 $<10\text{ ms}$ 內輸出反彈勝率 $P_{\text{bounce}}$。
4. **Two-Stage Reasoning (Guardrail + LLM CoT)**：
   - **Stage 1 (`rule_guardrail`)**：檢查是否收破需求區下緣、上影線 $>45\%$、區塊回測 $>3$ 次、`SMA20/60` 逆勢排列或 $P_{\text{bounce}}$ 低於門檻，違規者直接攔截。
   - **Stage 2 (`llm:<provider>` / `rule_fallback`)**：將確定性 JSON 與近 8 根 K 線傳入 Live LLM（如 `gemini-3.8-flash`），完成 5 步驟 CoT 脈絡與陷阱檢查。
5. **Risk Gating**：`RiskManagementEngine` 計算動態 $SL$、$TP$、$RR$ 與資金部位，嚴格校驗 $RR \ge 2.0$。
6. **Report Dispatch**：輸出標準化 `APPROVED` 或 `WAIT/NO_TRADE` 決策報告供 Human-in-the-Loop (HITL) 確認。

### 3.2 核心演算法虛擬碼 (Algorithm 1)
```python
Algorithm 1: Hybrid Technical & Price Action Agent (Hybrid TPA-Agent)
Input : Asset Symbol S, Timeframe TF, Capital C, Risk Fraction alpha (<= 0.02)
Output: Actionable Trading Setup & Decision Report R

01: S_norm <- DataIngestion.normalize_symbol(S)          // e.g. '2330' -> '2330.TW'
02: raw_data <- DataIngestion.fetch_ohlcv(S_norm, TF)
03: demand_zones, supply_zones <- ZoneEngine.detect_zones(raw_data)
04: current_price <- raw_data.close[-1]
05:
06: features <- FeatureExtractor.extract_single(raw_data, demand_zones, supply_zones)
07: win_prob <- ML_Engine.predict_win_rate(features)     // Scale-invariant XGBoost
08:
09: // 兩段式安全推理：確定性護欄 -> Live LLM CoT (離線自動降級)
10: eval_agent <- PlannerAgent.reason(current_price, demand_zones, supply_zones, features, win_prob, raw_data[-10:])
11:
12: IF eval_agent.approved == True THEN
13:     risk_eval <- RiskEngine.evaluate_long_setup(current_price, demand_zones[0], supply_zones[0], features.atr_14, win_prob, C, alpha)
14:     IF risk_eval.status == "APPROVED" THEN
15:         RETURN ReportInterface.generate_report(Status="APPROVED", risk_eval, eval_agent)
16:     END IF
17: END IF
18:
19: RETURN ReportInterface.generate_report(Status="WAIT/NO_TRADE", reason=risk_eval.rejection_reason or eval_agent.conflict_reason)
```

---

## 4. API & Data Schemas (資料格式與介面規範)

### 4.1 供需區結構化輸出 (`ZoneDetectionResult` JSON)
```json
{
  "symbol": "2330.TW",
  "timeframe": "1d",
  "current_price": 2145.0,
  "timestamp": "2026-12-10 00:00:00",
  "demand_zones": [
    {
      "zone_id": "DZ-29",
      "zone_type": "demand",
      "price_low": 2036.77,
      "price_high": 2091.28,
      "volume_poc": 2064.02,
      "retest_count": 1,
      "strength": "moderate",
      "is_active": true,
      "flipped": false
    }
  ],
  "supply_zones": [
    {
      "zone_id": "SZ-31",
      "zone_type": "supply",
      "price_low": 2155.70,
      "price_high": 2190.00,
      "volume_poc": 2172.85,
      "retest_count": 0,
      "strength": "fresh",
      "is_active": true,
      "flipped": false
    }
  ]
}
```

### 4.2 結構化決策報告輸出 (`StructuredDecisionReport` JSON)
```json
{
  "status": "WAIT/NO_TRADE",
  "timestamp": "2026-11-04 00:00:00",
  "symbol": "2330.TW",
  "timeframe": "1d",
  "action": "NO_TRADE",
  "entry_price": 2252.54,
  "stop_loss": 2184.61,
  "take_profit": 2254.82,
  "risk_reward_ratio": 0.03,
  "ml_win_probability": 0.5834,
  "reasoning_mode": "llm:gemini (gemini-3.8-flash)",
  "ideal_entry_price": 2229.00,
  "ideal_stop_loss": 2184.61,
  "ideal_take_profit": 2254.82,
  "ideal_risk_reward_ratio": 0.58,
  "ideal_entry_note": "Wait for deeper pullback inside Demand Zone DZ-29 to improve RR",
  "rejection_reason": "Risk-to-Reward ratio (0.03:1) below required threshold of 2.0:1.",
  "risk_control": {
    "max_capital_risk_pct": 0.0,
    "position_sizing_units": 0.0,
    "risk_capital_usd": 0.0
  }
}
```

---

## 5. Engineering Decisions & Trade-off Matrix (工程決策與權衡矩陣)

| 決策面向 | 採用架構 / 決策 | 替代方案 | 採納理由 |
| :--- | :--- | :--- | :--- |
| **數值與空間計算** | 100% 確定性 Python 演算法 | 多模態 LLM 直接視覺判讀圖表 | 徹底杜絕 LLM 的數值與幾何幻覺，保障邊界計算精確。 |
| **跨股價特徵設計** | `atr_pct`（ATR 佔收盤價百分比） | 原始價差 `atr_14` 直接入模 | 避免模型將台積電（2,000+ 元）與聯電/ETF（90 元）的絕對價差當成股價位階記憶而過擬合。 |
| **XGBoost 樹深與正則** | `max_depth=2`, `reg_lambda=20.0`, 時間序切分 | `max_depth=4` + 隨機切分 | 實測 `max_depth=4` 於 2024–2026 台股樣本外 AUC 掉至 `0.4588`；降深並強正則化後提升至 `0.5397`（F1 `0.6805`）。 |
| **推理與防呆架構** | 確定性護欄前置 + Live LLM CoT（含離線降級） | 完全由 LLM 決定進出場或純規則腳本 | 護欄可於 0ms 攔截破位與低勝率並節省 API 成本；Live LLM 則於模糊盤面精準捕捉緊鄰壓力陷阱。 |
| **回測模式切換** | Walk-Forward 回測預設 `use_llm=False` | 700 根回測逐根打外部 API | 保持數百根回測可於數秒內完成且不受 API Rate Limit 影響，單筆決策則開啟 `use_llm=True`。 |
| **動態均線 vs 趨勢線濾網** | 僅保留 `SMA20/60` 多空排列護欄 | 保留對角線趨勢線（`detect_trendlines`）或收緊停損 | 12 檔 `15m` 當沖 A/B 實測顯示，所有趨勢線規則皆劣於基準（平均報酬 `-0.61%` 至 `-1.67%`）；僅 `SMA20/60` 排列濾網讓 12 檔總和轉正（PF `1.06 -> 1.40`、DD `6.91% -> 6.07%`），原 7 檔基準組更從 `-0.93%` 提升至 `+2.93%`（PF `1.43`）。 |
| **盤中時段濾網 (ToD)** | 啟用 `use_tod_filter`（跳過 `09:00` 與 `11:00–12:30`） | 全時段開新倉或僅做早盤 (`< 11:00`) | 12 檔 `15m` 實測顯示，跳過開盤亂流與午盤量縮盤整讓平均報酬 `+0.20% -> +1.22%`（PF `1.40 -> 1.51`、DD `6.07% -> 5.24%`）；只做早盤會錯失尾盤趨勢（`-0.77%`）。 |
| **日線 MTF SMA 與 15m XGB** | 保留 `1d` XGBoost (`tw_stock_xgb.json`) 為預設；另建 `15m` 專訓模型供對照 | 強制覆蓋為 1 個月 `15m` XGB 或二元勝率 `15m` Hybrid XGB | 30 檔 60 天（31,812 根）15m 實測顯示，**R-Weighted** 對齊模型（`tw_hybrid_15m_rweighted_xgb.json`）可修正二元勝率模型的報酬排序反轉並降低回撤（DD `5.32%` vs `5.72%`），但因 15m 僅 60 天歷史，總報酬（`+45.45%`）仍略低於 3 年日線模型（`+57.65%`）。 |
| **15m ML 訓練目標對齊** | Hybrid 場景採 `R-Weighted`（`\|R\|` 加權）；Pure ML 場景採 `exit_same_day=True` + 成本 | Hybrid 直接套用二元 `net_ret > 0` 勝率分類 | 未加權二元分類偏好低波動保本單（`atr_pct` 佔 `0.168`），出現「勝率升但單筆虧損擴大」的反轉；改用 `Big-R (≥+1.0R)` 或 `R-Weighted` 後，樣本外 `AvgNetR` 與機率呈嚴格單調遞增。 |
| **執行機制** | 統一 `BrokerInterface` 漸進式切換（`notify` → `paper` → `live`） | 直接無人全自動實盤 API 下單 | 先透過 `notify` 與 `PaperBroker` + Discord Webhook 在真實盤中驗證訊號、滑價、移動停利與稅費，並保留熔斷護欄（最大持倉數／單日最大虧損），待申請券商 API（如永豐金 Shioaji）後無縫替換 `ShioajiBrokerStub`。 |

### 5.1 30 檔高周轉率台股 15m XGBoost 目標對齊消融實驗（OOS：`2026-11-30` → `2026-12-18`）

使用 Yahoo Finance 上限 **60 天 15m K 線**（30 檔共 **31,812 根 K 棒**），統一依時間序前 75% 訓練、後 25% 樣本外測試（無前視偏差）：

| 模型檔案 | 訓練規則 / 目標 | OOS AUC | Pure ML 報酬 | Hybrid 最佳門檻 | Hybrid 勝率 | Hybrid DD | Hybrid 30 檔總報酬 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `models/tw_stock_xgb.json` | 8 檔 3 年 `1d`（`h=10`, 無 EOD） | `0.5470` | `-293.31%` (`thr=0.58`) | `thr=0.58` | **`42.1%`** | `5.72%` | **`+57.65%`** |
| `models/tw_15m_matched_xgb.json` | 30 檔 `15m`（與 `1d` 完全同結構/超參） | `0.5403` | — | — | — | — | *(最高機率 `0.513`，`0.58` 無交易)* |
| `models/tw_daytrade_15m_xgb.json` | 30 檔 `15m` 當沖（`13:15` 平倉 + `0.32%` 成本） | `0.6100` | **`+20.00%`** (`thr=0.42`) | `thr=0.42` | `39.5%` | `2.38%` | `+11.63%` *(僅 71 筆)* |
| `models/tw_hybrid_15m_xgb.json` | 30 檔 `15m` Hybrid 雙向+移動停利+可留倉（二元勝率） | `0.5710` | — | `thr=0.35` | `37.3%` | `5.03%` | `+35.75%` *(排序反轉)* |
| `models/tw_hybrid_15m_bigr_xgb.json` | 同上 Hybrid，目標改為 `net_r >= +1.0R` | **`0.6139`** | — | `thr=0.13` | `37.4%` | `5.56%` | `-2.05%` *(正率僅 10.6%)* |
| `models/tw_hybrid_15m_rweighted_xgb.json` | 同上 Hybrid，依 `clip(\|R\|, 0.2, 4.0)` 加權 | `0.5562` | — | `thr=0.39` | `40.8%` | **`5.32%`** | **`+45.45%`** *(排序單調)* |

---

## 6. OpenSpec Integration (OpenSpec 整合)

本架構所有模組規格均已轉換為 OpenSpec 規範，位於 `openspec/changes/hybrid-tpa-agent/`：
- `proposal.md`：專案動機、變更範圍與 6 大 Capabilities 定義。
- `specs/`：6 大子功能規範（`market-data`, `zone-detection`, `win-rate-prediction`, `reasoning-agent`, `risk-management`, `report-generation`），全部通過 `openspec validate --all --strict` 嚴格驗證。
- `design.md`：包含完整上下文、架構圖、決策矩陣與降級策略。
- `tasks.md`：涵蓋 6 個開發階段、**18 項可驗證任務（18/18 已全數完成）**。

---

## 7. Version History (版本修訂紀錄)

| 版本 | 日期 | 作者 / 異動者 | 主要變更內容 (Summary of Changes) |
| :--- | :--- | :--- | :--- |
| **v1.0.0** | `2026-11-13` | Hybrid TPA-Agent Team | 完成初始架構定案、OpenSpec `hybrid-tpa-agent` 規劃與 6 大規格建立，撰寫初版 `DESIGN.md` 與 `README.md`。 |
| **v1.1.0** | `2026-11-22` | Hybrid TPA-Agent Team | 完成 6 階段共 18 項 OpenSpec 任務實作：建立 `src/` 模組（`data`, `engine`, `ml`, `agent`, `risk`, `report`, `evaluation`, `pipeline.py`）與 16 項基礎單元/整合測試。 |
| **v1.2.0** | `2026-12-10` | Hybrid TPA-Agent Team | **台股真實歷史 K 線與 ML 管線升級**：整合 `yfinance` 抓取 8 檔台股三年日線（各 727 根）與 `data/cache/` 快取；新增跨股價尺度不變特徵 `atr_pct` 與 `HistoricalDatasetBuilder`（Triple-Barrier Labeling）；修正 `ZoneEngine` 翻轉區塊耗盡判定；訓練並儲存 `models/tw_stock_xgb.json`（5,416 樣本，時間序測試 F1 `0.6805`）。 |
| **v1.3.0** | `2026-12-10` | Hybrid TPA-Agent Team | **真實 Walk-Forward 回測與 Live LLM API 整合**：重寫 `BacktestBenchmark` 為逐根滑動視窗真實管線回測（含交易成本與逐日 Mark-to-Market Max DD，`2330.TW` 取得 Avg RR `3.50:1`、PF `3.68`、+28.89%）；新增多供應商 `LLMClient`（Gemini / OpenAI / Anthropic）與 `.env` 載入，並於 `2330.TW` 完成 Live `gemini-3.8-flash` CoT 實測與 23 項單元測試全數通過。 |
| **v1.4.0** | `2026-12-10` | Hybrid TPA-Agent Team | **使用者互動體驗與文件全數同步**：新增 `analyze_stock.py` 支援互動式與 CLI 輸入任意股票代碼；新增台股上櫃 `.TWO` 自動偵測備援；同步更新 IEEE 論文 `conference_101719.tex`、`README.md` 與本設計文件 `DESIGN.md`。 |
| **v1.4.1** | `2026-12-10` | Hybrid TPA-Agent Team | **理想進場價格計畫（Ideal Entry Plan）**：於 `RiskManagementEngine` 新增 `compute_ideal_entry_plan()`，無論當下是否批准進場，皆輸出最佳回測掛單進場價、理想停損/停利與預期風報比，並於 `StructuredDecisionReport` 與 Markdown 簡報顯示（測試擴增至 24/24 全數通過）。 |
| **v1.5.0** | `2026-12-13` | Hybrid TPA-Agent Team | **台股多空雙向當沖模組與 7 檔高周轉實測**：新增 `SHORT` 供給區放空模組（`13:20` 強制平倉）、多單續漲留倉評估（`evaluate_long_continuation`）、訓練集 `T+1` 隔日強制出貨標籤（`exit_next_day`）、當沖證交稅減半試算（`0.15%` vs `0.30%`），並以 `scripts/benchmark_tw_daytrade.py` 完成 7 檔高周轉台股 `15m` 總和回測（測試擴增至 28/28 全數通過）。 |
| **v1.5.1** | `2026-12-13` | Hybrid TPA-Agent Team | **兩段式 ATR 移動停利（Trailing Take-Profit）**：將固定止盈升級為 `update_trailing_stop()`（1.0R 保本鎖利、1.5R 啟動 1.2x ATR 單向移動追蹤），同步整合至 `BacktestBenchmark` 與 `ReportInterface`（顯示 `TRAILING_ATR`、保本價與啟動價），7 檔當沖節省稅金達 `$45,763.65 TWD`（測試擴增至 29/29 全數通過）。 |
| **v1.5.2** | `2026-12-19` | Hybrid TPA-Agent Team | **趨勢線消融實驗與 `SMA20/60` 多空排列護欄**：經 12 檔 `15m` 當沖 A/B 對照驗證後移除無效的趨勢線（Trendline）偵測，保留 `SMA20`/`SMA60` 並正式接進 `PlannerAgent` 確定性護欄（`LONG` 阻擋 `SMA20 < SMA60`、`SHORT` 阻擋 `SMA20 > SMA60`）。7 檔當沖基準平均報酬由 `-0.93%` 提升至 **`+2.93%`**（PF `0.99 -> 1.43`、Max DD `7.72% -> 5.71%`、5/7 檔獲利），測試擴增至 30/30 全數通過。 |
| **v1.5.3** | `2026-12-19` | Hybrid TPA-Agent Team | **盤中時段濾網（`use_tod_filter`）與 MTF / 15m XGBoost 消融實測**：於 `BacktestBenchmark.run_hybrid_tpa()` 當沖模式新增 `use_tod_filter=True`（跳過 `09:00` 與 `11:00–12:30` 開新倉）。12 檔消融平均報酬 `+0.20% -> +1.22%`（PF `1.40 -> 1.51`、DD `6.07% -> 5.24%`）；7 檔正式基準 PF `1.44`、DD `5.62%`、平均報酬 `+1.69%`（`2330.TW` `+7.17%`、`2303.TW` `+9.71%`、`2891.TW` `+9.75%`）。並記錄 15m XGBoost 與日線 MTF SMA 驗證結論於權衡矩陣，30/30 測試全數通過。 |
| **v1.6.0** | `2026-12-19` | Hybrid TPA-Agent Team | **30 檔高周轉率台股 15m XGBoost 與 R 倍數對齊實驗**：於 `HistoricalDatasetBuilder` 新增 `exit_same_day` 參數（`13:15` 強制平倉 + 當沖成本）；抓取 30 檔 60 天 15m K 線（31,812 根）並新增 `train_tw_daytrade_15m.py`、`train_tw_15m_matched.py`、`train_tw_hybrid_15m.py` 與 `train_tw_hybrid_15m_bigr.py`。Pure ML 場景 `tw_daytrade_15m_xgb.json` 由 `-293.31%` 翻正至 **`+20.00%`**；Hybrid 場景 `tw_hybrid_15m_rweighted_xgb.json` 修正報酬排序反轉並達到 **`+45.45%`**（DD **`5.32%`**），保留 `tw_stock_xgb.json`（`+57.65%`）作為 Hybrid 預設模型。同步更新 `DESIGN.md`、`README.md` 與 `Hybrid_TPA_Agent.tex`。 |
| **v1.7.0** | `2026-12-19` | Hybrid TPA-Agent Team | **台股自動通知與模擬下單機器人（Discord Webhook）**：新增 `src/execution/` 模組（`models.py`、`broker_interface.py`、`discord_notifier.py`、`paper_broker.py`、`bot_runner.py`）與 `run_bot.py` CLI。支援 `notify` 推播、`paper` 模擬下單（SQLite 持久化、兩段式移動停利、當沖/留倉稅費、`13:20` 空單強制平倉、訊號去重、最大持倉與單日虧損熔斷），並預留 `ShioajiBrokerStub` 供未來永豐金 API 串接。已完成 Discord Webhook 實測連線，單元測試擴增至 **39/39 全數通過**。 |
