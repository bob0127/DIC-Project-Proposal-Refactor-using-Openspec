from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ZoneType(str, Enum):
    DEMAND = "demand"
    SUPPLY = "supply"


class ZoneStrength(str, Enum):
    FRESH = "fresh"  # 0 retests, high strength
    MODERATE = "moderate"  # 1-2 retests
    EXHAUSTED = "exhausted"  # >2 retests, vulnerable
    FLIPPED = "flipped"  # S/R flip occurred


class SwingType(str, Enum):
    HIGH = "swing_high"
    LOW = "swing_low"


class SwingPoint(BaseModel):
    index: int
    timestamp: str
    price: float
    swing_type: SwingType


class Zone(BaseModel):
    zone_id: str
    zone_type: ZoneType
    price_low: float
    price_high: float
    volume_poc: Optional[float] = None
    retest_count: int = 0
    strength: ZoneStrength = ZoneStrength.FRESH
    creation_index: int
    creation_time: str
    is_active: bool = True
    flipped: bool = False
    original_type: Optional[ZoneType] = None


class ZoneDetectionResult(BaseModel):
    symbol: str
    timeframe: str
    current_price: float
    timestamp: str
    demand_zones: List[Zone] = Field(default_factory=list)
    supply_zones: List[Zone] = Field(default_factory=list)
    swing_points: List[SwingPoint] = Field(default_factory=list)
    sma_levels: Dict[str, float] = Field(default_factory=dict)
