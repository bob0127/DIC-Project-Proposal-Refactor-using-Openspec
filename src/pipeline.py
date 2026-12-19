from typing import Optional
import pandas as pd
from src.agent.llm_client import LLMClient
from src.agent.reasoning_agent import PlannerAgent
from src.data.data_ingestion import DataIngestionEngine
from src.data.volume_profile import VolumeProfileEngine
from src.engine.zone_engine import ZoneEngine
from src.ml.feature_extractor import FeatureExtractor
from src.ml.win_rate_model import WinRateClassifier
from src.report.report_interface import ReportInterface, StructuredDecisionReport
from src.risk.risk_engine import RiskEvaluationResult, RiskManagementEngine, TradeAction


class HybridTPAAgentPipeline:
    """
    End-to-End Orchestrator for the Hybrid Technical & Price Action Agent.
    Supports Taiwan stocks (e.g., '2330.TW', '0050.TW', '2317.TW'), US stocks,
    and cryptocurrencies ('BTCUSDT').
    Executes the 4-tier decoupled pipeline:
    Data Ingestion -> Spatial Zone Detection -> ML Win-Rate Inference ->
    LLM CoT Reasoning -> Dynamic Risk Control -> Structured Report.
    """

    def __init__(
        self,
        swing_window: int = 4,
        impulse_threshold_mult: float = 1.3,
        min_win_rate: float = 0.65,
        min_rr_ratio: float = 2.0,
        account_balance: float = 1000000.0,
        risk_pct_per_trade: float = 0.015,
        model_path: Optional[str] = None,
        use_llm: bool = True,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
    ):
        self.ingestion = DataIngestionEngine()
        self.vp_engine = VolumeProfileEngine(default_bins=30)
        self.zone_engine = ZoneEngine(
            swing_window=swing_window,
            impulse_threshold_mult=impulse_threshold_mult,
        )
        self.feature_extractor = FeatureExtractor()
        self.classifier = WinRateClassifier(
            threshold=min_win_rate,
            model_path=model_path,
            auto_load_default=True,
        )
        self.agent = PlannerAgent(
            llm_client=LLMClient(provider=llm_provider, model=llm_model),
            use_llm=use_llm,
        )
        self.risk_engine = RiskManagementEngine(
            min_rr_ratio=min_rr_ratio,
            min_win_rate=min_win_rate,
            default_risk_pct=risk_pct_per_trade,
        )
        self.account_balance = account_balance

    def run(
        self,
        symbol: str = "2330.TW",
        timeframe: str = "1d",
        limit: int = 300,
        df: Optional[pd.DataFrame] = None,
        source: str = "auto",
        compute_vp: bool = True,
        direction: str = "AUTO",
    ) -> StructuredDecisionReport:
        """
        Executes one full decision cycle on the given asset and timeframe.
        Supports LONG, SHORT, or AUTO (selects highest-conviction side).
        """
        norm_symbol = self.ingestion.normalize_symbol(symbol)

        # 1. Acquire & Validate Data
        if df is None:
            df = self.ingestion.fetch_ohlcv(
                symbol=norm_symbol, timeframe=timeframe, limit=limit, source=source
            )

        current_price = float(df["close"].iloc[-1])
        timestamp = str(df["timestamp"].iloc[-1])

        # 2. Volume Profile & Deterministic Zone Engine
        if compute_vp:
            self.vp_engine.compute_volume_profile(df)
        zone_result = self.zone_engine.detect_zones(df, symbol=norm_symbol, timeframe=timeframe)

        # 3. Spatial Feature Extraction & ML Win-Rate Classification
        if self.classifier.model is None and len(df) >= 120:
            self.classifier.train_from_ohlcv(
                df.iloc[:-1].reset_index(drop=True),
                symbol=norm_symbol,
                timeframe=timeframe,
            )

        features = self.feature_extractor.extract_single(df, zone_result)
        long_pred = self.classifier.predict_win_rate(features)
        short_pred = self.classifier.predict_short_win_rate(features)

        req_dir = direction.strip().upper()
        if req_dir == "AUTO":
            if zone_result.supply_zones and (
                not zone_result.demand_zones
                or (short_pred.meets_threshold and not long_pred.meets_threshold)
                or (
                    features.dist_to_supply_atr < features.dist_to_demand_atr
                    and short_pred.bounce_probability > long_pred.bounce_probability
                )
            ):
                chosen_dir = "SHORT"
            else:
                chosen_dir = "LONG"
        else:
            chosen_dir = req_dir if req_dir in ("LONG", "SHORT") else "LONG"

        ml_prediction = short_pred if chosen_dir == "SHORT" else long_pred

        # 4. LLM Price Action CoT Context Reasoning
        agent_eval = self.agent.reason(
            current_price=current_price,
            latest_close=current_price,
            zone_result=zone_result,
            features=features,
            ml_prediction=ml_prediction,
            recent_bars=df.tail(10),
            direction=chosen_dir,
        )

        # 5. Dynamic Risk Management & Boundary Enforcement
        target_demand = zone_result.demand_zones[0] if zone_result.demand_zones else None
        target_supply = zone_result.supply_zones[0] if zone_result.supply_zones else None

        if chosen_dir == "SHORT":
            if target_supply is not None:
                risk_eval = self.risk_engine.evaluate_short_setup(
                    current_price=current_price,
                    supply_zone=target_supply,
                    opposing_demand_zone=target_demand,
                    atr=features.atr_14,
                    win_probability=ml_prediction.bounce_probability,
                    account_balance=self.account_balance,
                )
            else:
                ideal = self.risk_engine.compute_ideal_short_entry_plan(
                    current_price=current_price,
                    supply_zone=None,
                    opposing_demand_zone=target_demand,
                    atr=features.atr_14,
                )
                risk_eval = RiskEvaluationResult(
                    action=TradeAction.WAIT_NO_TRADE,
                    status="NO_SUPPLY_ZONE",
                    entry_price=current_price,
                    stop_loss=0.0,
                    take_profit=0.0,
                    risk_reward_ratio=0.0,
                    win_probability=ml_prediction.bounce_probability,
                    expected_value=-1.0,
                    position_size_units=0.0,
                    risk_capital=0.0,
                    account_balance=self.account_balance,
                    rejection_reason="No active supply zone detected within reasonable proximity.",
                    force_close_rule="13:20 強制平倉 (台股當沖做空不留倉，享證交稅減半 0.15%)",
                    **ideal,
                )
        else:
            cont = self.risk_engine.evaluate_long_continuation(
                rsi_14=features.rsi_14,
                momentum_5=features.momentum_5,
                volume_zscore_20=features.volume_zscore_20,
                dist_to_supply_atr=features.dist_to_supply_atr,
                lower_wick_ratio=features.lower_wick_ratio,
                upper_wick_ratio=features.upper_wick_ratio,
            )
            if target_demand is not None:
                risk_eval = self.risk_engine.evaluate_long_setup(
                    current_price=current_price,
                    demand_zone=target_demand,
                    opposing_supply_zone=target_supply,
                    atr=features.atr_14,
                    win_probability=ml_prediction.bounce_probability,
                    account_balance=self.account_balance,
                )
            else:
                ideal = self.risk_engine.compute_ideal_entry_plan(
                    current_price=current_price,
                    demand_zone=None,
                    opposing_supply_zone=target_supply,
                    atr=features.atr_14,
                )
                risk_eval = RiskEvaluationResult(
                    action=TradeAction.WAIT_NO_TRADE,
                    status="NO_DEMAND_ZONE",
                    entry_price=current_price,
                    stop_loss=0.0,
                    take_profit=0.0,
                    risk_reward_ratio=0.0,
                    win_probability=ml_prediction.bounce_probability,
                    expected_value=-1.0,
                    position_size_units=0.0,
                    risk_capital=0.0,
                    account_balance=self.account_balance,
                    rejection_reason="No active demand zone detected within reasonable proximity.",
                    **ideal,
                )
            risk_eval.overnight_hold_advice = cont["overnight_hold_advice"]
            risk_eval.continuation_score = cont["continuation_score"]
            # Populate TWSE halved-tax estimate for ideal/planned position even if WAIT
            est_units = risk_eval.position_size_units
            if est_units <= 0 and risk_eval.ideal_entry_price > risk_eval.ideal_stop_loss > 0:
                est_units = (self.account_balance * self.risk_engine.risk_pct) / (
                    risk_eval.ideal_entry_price - risk_eval.ideal_stop_loss
                )
            if est_units > 0:
                fees = self.risk_engine.calculate_tw_fees(est_units * (risk_eval.ideal_entry_price or current_price))
                risk_eval.day_trade_tax_twd = fees["day_trade_tax_twd"]
                risk_eval.overnight_tax_twd = fees["overnight_tax_twd"]
                risk_eval.day_trade_tax_saved_twd = fees["day_trade_tax_saved_twd"]
                risk_eval.brokerage_fee_twd = fees["brokerage_fee_twd"]

        # 6. Report Generation
        dynamic_sr = {}
        if zone_result.sma_levels:
            dynamic_sr["sma_levels"] = zone_result.sma_levels
            if "SMA20" in zone_result.sma_levels and "SMA60" in zone_result.sma_levels:
                dynamic_sr["sma_alignment"] = (
                    "bullish"
                    if zone_result.sma_levels["SMA20"] >= zone_result.sma_levels["SMA60"]
                    else "bearish"
                )

        return ReportInterface.generate_report(
            symbol=norm_symbol,
            timeframe=timeframe,
            current_price=current_price,
            agent_eval=agent_eval,
            risk_eval=risk_eval,
            timestamp=timestamp,
            min_rr_ratio=self.risk_engine.min_rr_ratio,
            min_win_rate=self.risk_engine.min_win_rate,
            dynamic_sr=dynamic_sr,
        )
