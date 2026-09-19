from typing import List, Dict, Optional
from pydantic import BaseModel, ConfigDict
from langchain_core.messages import BaseMessage

class PipelineState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: List[BaseMessage] = []
    flats: List[Dict] = []
    enriched_flats: List[Dict] = []

    # Intent fields
    town: Optional[str] = None
    flat_type: Optional[str] = None
    max_price: Optional[int] = None
    mrt_radius: Optional[int] = None
    mrt_station: Optional[str] = None

    # Valuation horizon (extracted from intent, e.g. "value in 2028")
    # Defaults to current year/month in valuation_node if not set.
    target_year: Optional[int] = None
    target_month: Optional[int] = None

    # Aggregate of xgb_valuation across returned flats (min/median/max
    # estimate, model metadata, count of flats valued). Set by valuation_node.
    valuation_summary: Optional[Dict] = None
