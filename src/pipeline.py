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
    ) -> StructuredDecisionReport:
        """
        Executes one full decision cycle on the given asset and timeframe.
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
        # If no pre-trained real model is loaded yet and we have enough history,
        # train strictly on past bars [:-1] to avoid lookahead leakage.
        if self.classifier.model is None and len(df) >= 120:
            self.classifier.train_from_ohlcv(
                df.iloc[:-1].reset_index(drop=True),
                symbol=norm_symbol,
                timeframe=timeframe,
            )

        features = self.feature_extractor.extract_single(df, zone_result)
        ml_prediction = self.classifier.predict_win_rate(features)

        # 4. LLM Price Action CoT Context Reasoning
        agent_eval = self.agent.reason(
            current_price=current_price,
            latest_close=current_price,
            zone_result=zone_result,
            features=features,
            ml_prediction=ml_prediction,
            recent_bars=df.tail(10),
        )

        # 5. Dynamic Risk Management & Boundary Enforcement
        target_demand = zone_result.demand_zones[0] if zone_result.demand_zones else None
        target_supply = zone_result.supply_zones[0] if zone_result.supply_zones else None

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

        # 6. Report Generation
        return ReportInterface.generate_report(
            symbol=norm_symbol,
            timeframe=timeframe,
            current_price=current_price,
            agent_eval=agent_eval,
            risk_eval=risk_eval,
            timestamp=timestamp,
            min_rr_ratio=self.risk_engine.min_rr_ratio,
            min_win_rate=self.risk_engine.min_win_rate,
        )
