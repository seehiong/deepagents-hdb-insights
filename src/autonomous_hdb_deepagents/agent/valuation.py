"""
valuation.py
------------
Valuation node for the HDB DeepAgent pipeline.

Loads the trained XGBoost model (hdb_model.bst) and scaler metadata
(hdb_scaler.json) from the sibling hdb-price-predictor project and
produces a price estimate for every enriched flat in PipelineState.

The same three-mode logic used by the browser engine applies here:
  * target_year <= latest_complete_year  ->  pure XGBoost (growthFactor = 1.0)
  * target_year >  latest_complete_year  ->  XGBoost x index-growth multiplier

Feature order, MinMax scale/min, the forecast cutoff year, the annual growth
rate and the published MAPE are all read from the model artefacts, so
retraining the sibling project and copying its models/ directory is enough to
update this node.

Model path resolution (checked in order):
  1. HDB_MODELS_DIR env var (absolute path to the models/ directory)
  2. ../../hdb-price-predictor/models/  (sibling repo layout)
"""

import json
import math
import os
import re
from datetime import datetime
from typing import Optional

import numpy as np
import xgboost as xgb

from autonomous_hdb_deepagents.agent import config  # noqa: F401  (loads .env)
from autonomous_hdb_deepagents.agent.state import PipelineState

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(__file__)
# Default sibling layout:  .../autonomous-hdb-deepagents/  and
#                           .../hdb-price-predictor/
_SIBLING_MODELS = os.path.normpath(
    os.path.join(_THIS_DIR, "..", "..", "..", "..", "hdb-price-predictor", "models")
)

def _resolve_models_dir() -> str:
    env = os.environ.get("HDB_MODELS_DIR")
    if env and os.path.isdir(env):
        return env
    if os.path.isdir(_SIBLING_MODELS):
        return _SIBLING_MODELS
    raise FileNotFoundError(
        "Cannot locate hdb-price-predictor/models/. "
        "Set the HDB_MODELS_DIR environment variable to the absolute path."
    )

# ---------------------------------------------------------------------------
# Constants  (mirror pipeline_public/03_train_model.py)
# ---------------------------------------------------------------------------
MRT_WALKABLE_KM = 0.4
MRT_FALLBACK_KM = 0.513    # island-wide median when distance is unknown
FALLBACK_GROWTH = 0.025
NEUTRAL_MONTH   = 6        # mid-year avoids seasonal artefact in sale_month

# Used only when models/metrics.json is absent; hdb.mape is read from it.
FALLBACK_MAPE_HDB = 0.0722


# ---------------------------------------------------------------------------
# Lazy-loaded singletons  (loaded once per process, not on import)
# ---------------------------------------------------------------------------
_booster: Optional[xgb.Booster] = None
_scaler_meta: Optional[dict] = None
_feature_names: Optional[list] = None
_feature_idx: Optional[dict] = None
_mape_hdb: float = FALLBACK_MAPE_HDB


def _load_model() -> None:
    global _booster, _scaler_meta, _feature_names, _feature_idx, _mape_hdb
    if _booster is not None:
        return
    models_dir = _resolve_models_dir()

    # Both files are the same UBJSON; xgboost warns on the .bst extension
    # because it cannot infer the format from it.
    bst_path = next(
        (p for p in (os.path.join(models_dir, "hdb_model.ubj"),
                     os.path.join(models_dir, "hdb_model.bst"))
         if os.path.isfile(p)),
        os.path.join(models_dir, "hdb_model.bst"),
    )
    scaler_path = os.path.join(models_dir, "hdb_scaler.json")

    print(f"[VALUATION] Loading XGBoost model  : {bst_path}")
    b = xgb.Booster()
    b.load_model(bst_path)
    _booster = b

    print(f"[VALUATION] Loading scaler metadata: {scaler_path}")
    with open(scaler_path) as fh:
        scaler_meta = json.load(fh)
    _scaler_meta = scaler_meta

    # Feature order comes from the scaler so it can never drift from the model.
    feature_names = scaler_meta["feature_names"]
    _feature_names = feature_names
    _feature_idx = {n: i for i, n in enumerate(feature_names)}

    # Confidence band uses the published holdout MAPE, as app.js does.
    metrics_path = os.path.join(models_dir, "metrics.json")
    if os.path.isfile(metrics_path):
        try:
            with open(metrics_path) as fh:
                mape = (json.load(fh).get("hdb") or {}).get("mape")
            if isinstance(mape, (int, float)):
                _mape_hdb = mape / 100.0
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[VALUATION] metrics.json unreadable, using fallback MAPE. {exc}")

    cutoff = scaler_meta.get("latest_complete_year", "unknown")
    growth = scaler_meta.get("annual_growth", FALLBACK_GROWTH)
    print(
        f"[VALUATION] Ready  (cutoff={cutoff}, annual_growth={growth:.2%}, "
        f"mape={_mape_hdb:.2%}, features={len(feature_names)})"
    )


def _model() -> tuple[xgb.Booster, dict, list, dict]:
    """
    Load the model if needed and return its four globals as guaranteed
    non-None values.

    _load_model() either raises or populates all four module globals before
    returning; this asserts that contract once, in one place, so every caller
    below works with real values instead of the Optional-typed globals that
    Pylance otherwise can't narrow across a function call.
    """
    _load_model()
    assert _booster is not None
    assert _scaler_meta is not None
    assert _feature_names is not None
    assert _feature_idx is not None
    return _booster, _scaler_meta, _feature_names, _feature_idx


# ---------------------------------------------------------------------------
# Forecast adjustment  (mirrors getForecastAdjustment in app.js)
# ---------------------------------------------------------------------------
def _forecast_adjustment(target_year: int, target_month: int = NEUTRAL_MONTH) -> dict:
    _, meta, _, _ = _model()

    cutoff = meta.get("latest_complete_year") or meta.get("latest_year") or target_year
    growth = meta.get("annual_growth") or FALLBACK_GROWTH

    if target_year <= cutoff:
        # Historical or at-cutoff -> pure XGBoost, no index multiplication
        return {
            "model_year":      target_year,
            "model_month":     target_month,
            "growth_factor":   1.0,
            "years_projected": 0.0,
            "growth_rate":     0.0,
            "mode":            "comparable" if target_year == cutoff else "historical",
        }

    # Forward projection
    month = max(1, min(12, target_month))
    years_projected = max(0.0, (target_year - cutoff - 1) + month / 12)
    return {
        "model_year":      cutoff,
        "model_month":     NEUTRAL_MONTH,   # avoid seasonal cliff artefact
        "growth_factor":   math.pow(1 + growth, years_projected),
        "years_projected": years_projected,
        "growth_rate":     growth,
        "mode":            "forward",
    }


# ---------------------------------------------------------------------------
# Row parsing helpers: map list-hdb-flats columns onto trained features.
# ---------------------------------------------------------------------------
def _parse_storey(storey_range, default: float = 8.0) -> float:
    """'10 TO 12' -> 11.0 (the midpoint, which is what storey_avg means)."""
    if storey_range is None:
        return default
    if isinstance(storey_range, (int, float)):
        return float(storey_range)
    parts = re.findall(r"\d+", str(storey_range))
    if len(parts) >= 2:
        return (float(parts[0]) + float(parts[1])) / 2.0
    if len(parts) == 1:
        return float(parts[0])
    return default


def _parse_sale_period(month_str):
    """'2017-01' -> (2017, 1). Returns (None, None) when unparseable."""
    if not month_str:
        return None, None
    parts = re.findall(r"\d+", str(month_str))
    if len(parts) >= 2:
        return int(parts[0]), max(1, min(12, int(parts[1])))
    if len(parts) == 1 and len(parts[0]) == 4:
        return int(parts[0]), NEUTRAL_MONTH
    return None, None


def _normalise_flat_model(flat_model, default: str = "Model A") -> str:
    """
    Match a DB flat_model to the model's one-hot vocabulary, case-insensitively.

    The DB and the training vocabulary agree on spelling for every value except
    casing edge cases, but 'MAISONETTE' appears in the resale data without a
    matching one-hot column; it maps to the closest trained category rather
    than silently leaving every flat_model column at zero.
    """
    if not flat_model or _feature_idx is None or _feature_names is None:
        return default
    raw = str(flat_model).strip()
    if f"flat_model_{raw}" in _feature_idx:
        return raw
    lowered = raw.lower()
    for name in _feature_names:
        if not name.startswith("flat_model_"):
            continue
        candidate = name[len("flat_model_"):]
        if candidate.lower() == lowered:
            return candidate
    if lowered == "maisonette":
        return "Model A-Maisonette"
    return default


def _mrt_km(flat, default: float = MRT_FALLBACK_KM) -> float:
    """
    Distance to the nearest MRT in km, for the mrt_distance_km feature.

    Prefers `dist_km`, the unrounded value mrt_node carries alongside the
    display string; `dist_formatted` is lossy ("1.3km") and only a fallback.
    """
    exact = flat.get("dist_km")
    if isinstance(exact, (int, float)) and exact >= 0:
        return float(exact)
    return _parse_mrt_km(flat.get("dist_formatted"), default)


def _parse_mrt_km(dist_formatted, default: float = MRT_FALLBACK_KM) -> float:
    """Convert mrt_node's display string ('367m' / '1.1km') back to km."""
    text = str(dist_formatted or "").strip().lower()
    if not text or text == "n/a":
        return default
    try:
        if text.endswith("km"):
            return float(text[:-2])
        if text.endswith("m"):
            return float(text[:-1]) / 1000.0
    except ValueError:
        return default
    return default


# ---------------------------------------------------------------------------
# Public API: value a single flat
# ---------------------------------------------------------------------------
def value_flat(
    town: str,
    flat_type: str,
    floor_area_sqm: float,
    storey: float,
    lease_commence_year: int,
    target_year: int,
    target_month: int = NEUTRAL_MONTH,
    flat_model: str = "Model A",
    mrt_distance_km: float = MRT_FALLBACK_KM,
) -> dict:
    """
    Return a valuation dict for one HDB flat.

    Unknown categorical values (flat_type / flat_model / town not in
    the training vocabulary) are handled by leaving all one-hot columns
    at zero, which prices the flat as a generic unit -- still useful.
    """
    booster, meta, feature_names, feature_idx = _model()

    adj = _forecast_adjustment(target_year, target_month)

    remaining_lease = max(1.0, min(99.0, (lease_commence_year + 99.0) - target_year))

    # Build raw feature vector using the model's own feature order
    raw = np.zeros(len(feature_names), dtype=np.float32)

    raw[feature_idx["floor_area_sqm"]]        = floor_area_sqm
    raw[feature_idx["storey_avg"]]             = storey
    raw[feature_idx["sale_year"]]              = float(adj["model_year"])
    raw[feature_idx["sale_month"]]             = float(adj["model_month"])
    raw[feature_idx["remaining_lease_years"]]  = remaining_lease
    raw[feature_idx["mrt_distance_km"]]        = mrt_distance_km
    raw[feature_idx["mrt_walkable"]]           = (
        1.0 if mrt_distance_km <= MRT_WALKABLE_KM else 0.0
    )

    ft_col = f"flat_type_{flat_type.upper()}"
    if ft_col in feature_idx:
        raw[feature_idx[ft_col]] = 1.0

    fm_col = f"flat_model_{flat_model}"
    if fm_col in feature_idx:
        raw[feature_idx[fm_col]] = 1.0

    town_col = f"town_{town.upper()}"
    if town_col in feature_idx:
        raw[feature_idx[town_col]] = 1.0

    # MinMax scale:  x_scaled = x * scale + min  (same formula as app.js)
    scale  = np.array(meta["scale"], dtype=np.float32)
    min_v  = np.array(meta["min"],   dtype=np.float32)
    scaled = raw * scale + min_v

    # XGBoost predict
    dmat     = xgb.DMatrix(scaled.reshape(1, -1), feature_names=feature_names)
    raw_pred = float(booster.predict(dmat)[0])

    price = max(150_000.0, raw_pred * adj["growth_factor"])
    sqft  = floor_area_sqm * 10.7639

    return {
        "estimated_price":   round(price),
        "range_low":         round(price * (1 - _mape_hdb)),
        "range_high":        round(price * (1 + _mape_hdb)),
        "psm":               round(price / floor_area_sqm),
        "psf":               round(price / sqft),
        "remaining_lease":   round(remaining_lease, 1),
        "mape_pct":          round(_mape_hdb * 100, 2),
        "mode":              adj["mode"],
        "years_projected":   round(adj["years_projected"], 2),
        "growth_rate_pct":   round(adj["growth_rate"] * 100, 2),
    }


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------
async def valuation_node(state: PipelineState) -> PipelineState:
    """
    Adds an 'xgb_valuation' dict to each flat in state.enriched_flats.

    Reads:
      flat.town, flat.flat_type          (from resale_node)
      flat.dist_km                       (from mrt_node; exact, preferred)
      flat.dist_formatted                (from mrt_node; lossy display fallback)
      state.target_year / target_month   (from intent_node, or current date)

    Falls back gracefully: missing model files or malformed flat rows
    set xgb_valuation=None and log a warning; the pipeline continues.
    """
    now          = datetime.now()
    target_year  = getattr(state, "target_year",  None) or now.year
    target_month = getattr(state, "target_month", None) or now.month

    try:
        _load_model()
    except FileNotFoundError as exc:
        print(f"[VALUATION] Model not found - skipping. {exc}")
        return state

    valued = []
    estimated_ok = 0
    for flat in state.enriched_flats:
        try:
            town = (flat.get("town") or "").upper().strip()
            ft   = (flat.get("flat_type") or "4 ROOM").upper().strip()

            # The `or` guards cover blanks in the 1990-2014 files.
            area = float(flat.get("floor_area_sqm") or 90.0)
            storey = _parse_storey(flat.get("storey_range"))
            lease_yr = int(flat.get("lease_commence_date") or 1995)
            fmodel = _normalise_flat_model(flat.get("flat_model"))
            mrt_km = _mrt_km(flat)

            # Track which inputs were real vs assumed, so the summary can say
            # how much weight an estimate deserves.
            assumed = [
                label for label, present in (
                    ("floor_area_sqm", flat.get("floor_area_sqm")),
                    ("storey_range", flat.get("storey_range")),
                    ("lease_commence_date", flat.get("lease_commence_date")),
                    ("flat_model", flat.get("flat_model")),
                ) if not present
            ]

            valuation = value_flat(
                town=town,
                flat_type=ft,
                floor_area_sqm=area,
                storey=storey,
                lease_commence_year=lease_yr,
                target_year=target_year,
                target_month=target_month,
                flat_model=fmodel,
                mrt_distance_km=mrt_km,
            )
            valuation["assumed_fields"] = assumed
            valuation["inputs"] = {
                "floor_area_sqm": area,
                "storey_avg": storey,
                "lease_commence_year": lease_yr,
                "flat_model": fmodel,
                "mrt_distance_km": round(mrt_km, 3),
            }

            # A listed price is only comparable to the estimate when both refer
            # to the same point in time. Comparing a 2017 transaction against a
            # 2026 valuation measures elapsed market growth, not mispricing.
            sale_year, _sale_month = _parse_sale_period(flat.get("month"))
            listed = flat.get("resale_price")
            if listed is not None and sale_year == target_year:
                listed = float(listed)
                est = valuation["estimated_price"]
                valuation["listed_vs_estimate_pct"] = round(
                    (listed - est) / est * 100, 1
                )
                valuation["comparable_to_listed"] = True
            else:
                valuation["comparable_to_listed"] = False
                valuation["listed_sale_year"] = sale_year

            flat["xgb_valuation"] = valuation
            estimated_ok += 1

        except Exception as exc:
            print(
                f"[VALUATION] Could not value flat "
                f"{flat.get('block')} {flat.get('street_name')}: {exc}"
            )
            flat["xgb_valuation"] = None

        valued.append(flat)

    cutoff  = (_scaler_meta or {}).get("latest_complete_year", now.year)
    mode    = (
        "historical back-test" if target_year < now.year
        else "comparable valuation" if target_year <= cutoff
        else "forward projection"
    )
    print(
        f"[VALUATION] Valued {estimated_ok}/{len(valued)} flats "
        f"(target={target_year}-{target_month:02d}, mode={mode})"
    )
    ests = sorted(
        f["xgb_valuation"]["estimated_price"]
        for f in valued
        if f.get("xgb_valuation")
    )
    if ests:
        mid = len(ests) // 2
        median = ests[mid] if len(ests) % 2 else (ests[mid - 1] + ests[mid]) / 2
        state.valuation_summary = {
            "flats_valued":    len(ests),
            "flats_total":     len(valued),
            "min_estimate":    ests[0],
            "median_estimate": round(median),
            "max_estimate":    ests[-1],
            "target_year":     target_year,
            "target_month":    target_month,
            "mode":            mode,
            "mape_pct":        round(_mape_hdb * 100, 2),
            "model_cutoff":    cutoff,
        }

    state.enriched_flats = valued
    return state
