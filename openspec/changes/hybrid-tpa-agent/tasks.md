# Tasks: Hybrid Technical & Price Action Agent (Hybrid TPA-Agent)

## 1. Environment & Data Pipeline Setup

- [x] 1.1 Set up Python project environment, verify dependencies (`pandas`, `numpy`, `xgboost`, `scikit-learn`, `pydantic`) install cleanly
- [x] 1.2 Implement Data Ingestion Engine for fetching historical OHLCV data from CCXT or Binance API and verify data integrity with automated schema tests
- [x] 1.3 Implement horizontal Volume Profile computation with binning and verify calculation accuracy against test benchmark data

## 2. Deterministic Price Action & S&D Zone Engine

- [x] 2.1 Implement rolling window Swing High and Swing Low detection algorithm and verify pivot detection across historical sample data
- [x] 2.2 Implement Supply and Demand Zone identification logic based on price consolidation and expansion candles, and verify zone boundary outputs
- [x] 2.3 Implement Support/Resistance flip (S/R Flip) tracking logic when zones are breached, and verify state transitions with unit tests

## 3. Machine Learning Win-Rate Prediction Engine

- [x] 3.1 Implement spatial and technical feature extraction pipeline (ATR, RSI, Volume Z-Score, distance to nearest zones) and verify feature matrix shape and bounds
- [x] 3.2 Train and calibrate XGBoost classification model on labeled historical bounce/breakout dataset and verify AUC-ROC and F1 metrics exceed baseline
- [x] 3.3 Build real-time ML inference wrapper that outputs probability scores and verify sub-50ms inference latency

## 4. LLM Reasoning Agent & Domain Knowledge Base

- [x] 4.1 Construct Price Action Domain Knowledge Base containing S/R Flip, ChoCh, liquidity sweep, and Pinbar heuristics in prompt templates
- [x] 4.2 Implement Planner & Reasoning Agent using Chain-of-Thought (CoT) prompts to synthesize spatial zones and ML probabilities, verifying reasoning trace consistency
- [x] 4.3 Implement rule-based anomaly detector to reject setups with conflicting indicators and verify contradictory test cases are correctly blocked

## 5. Dynamic Risk Management & Decision Engine

- [x] 5.1 Implement dynamic Stop-Loss (zone boundary + ATR buffer) and Take-Profit (opposing zone boundary) calculation, verifying math against test cases
- [x] 5.2 Implement risk filter enforcing minimum Risk-to-Reward Ratio ($RR \ge 2.0$) and minimum win probability ($P \ge 0.65$), verifying filter rejection on sub-threshold setups
- [x] 5.3 Implement position sizing calculator based on fixed fractional risk percentage and verify risk bounds do not exceed 2% per trade

## 6. Report Generation & System Integration

- [x] 6.1 Implement Structured Report Interface producing JSON and Markdown trade briefs, verifying output against the defined schemas
- [x] 6.2 Build end-to-end integration test executing the full pipeline from raw data to final report generation and verify end-to-end execution passes
- [x] 6.3 Run historical backtesting evaluation comparing Hybrid TPA-Agent against traditional MA crossover and pure XGBoost strategies, verifying Win Rate, RR, and Max Drawdown metrics

## Workflow follow-up

- Validate all OpenSpec specs and change status.
- Sync delta specs to main specs upon completion.
- Archive the change after implementation and test verification are complete.

