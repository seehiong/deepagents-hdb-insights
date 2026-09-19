"""
Tests for the XGBoost valuation node.

Two things are pinned here:

  * parity with the browser engine (hdb-price-predictor/app.js), since this is
    a port of `getForecastAdjustment` and the scaling it feeds;
  * the correctness guards added while integrating it -- real features instead
    of generic fallbacks, exact MRT distance, and the time-comparability rule
    that stops a 1998 sale being reported as a bargain against a 2026 estimate.

Tests needing the trained model are marked `model` and skip when the sibling
hdb-price-predictor checkout is absent.
"""

import asyncio
import math

import pytest

from autonomous_hdb_deepagents.agent import valuation as v
from autonomous_hdb_deepagents.agent.state import PipelineState

try:
    v._load_model()
    MODEL_AVAILABLE = True
except Exception:  # FileNotFoundError, or xgboost failing to load
    MODEL_AVAILABLE = False

needs_model = pytest.mark.skipif(
    not MODEL_AVAILABLE, reason="hdb-price-predictor models/ not available"
)


def _flat(**overrides):
    """A complete, modern resale row -- the shape list-hdb-flats returns."""
    row = dict(
        town="BISHAN", flat_type="4 ROOM", block="123", street_name="BISHAN ST 12",
        month="2026-03", storey_range="10 TO 12", floor_area_sqm=105.0,
        flat_model="Improved", lease_commence_date=1987, resale_price=880000,
        dist_km=0.3670, dist_formatted="367m",
    )
    row.update(overrides)
    return row


def _value(rows, year=2026, month=9):
    state = PipelineState(enriched_flats=rows, target_year=year, target_month=month)
    return asyncio.run(v.valuation_node(state))


# ---------------------------------------------------------------------------
# Row parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value,expected", [
    ("10 TO 12", 11.0),      # storey_avg is the band midpoint
    ("01 TO 03", 2.0),
    ("07 TO 09", 8.0),
    ("10", 10.0),
    (None, 8.0),             # documented fallback
    ("", 8.0),
])
def test_parse_storey(value, expected):
    assert v._parse_storey(value) == expected


@pytest.mark.parametrize("value,expected", [
    ("2017-01", (2017, 1)),
    ("2026-09", (2026, 9)),
    ("1998", (1998, v.NEUTRAL_MONTH)),
    (None, (None, None)),
    ("", (None, None)),
])
def test_parse_sale_period(value, expected):
    assert v._parse_sale_period(value) == expected


@needs_model
@pytest.mark.parametrize("value,expected", [
    ("Improved", "Improved"),
    ("improved", "Improved"),          # case-insensitive
    ("IMPROVED", "Improved"),
    ("MAISONETTE", "Model A-Maisonette"),  # in the data, absent from the model
    ("Nonexistent Model", "Model A"),      # unknown -> documented default
    (None, "Model A"),
])
def test_normalise_flat_model(value, expected):
    assert v._normalise_flat_model(value) == expected


# ---------------------------------------------------------------------------
# MRT distance: exact value must win over the rounded display string
# ---------------------------------------------------------------------------
def test_mrt_km_prefers_exact_over_display_string():
    assert v._mrt_km({"dist_km": 0.36742, "dist_formatted": "367m"}) == 0.36742


def test_mrt_km_falls_back_to_display_string():
    """Rows produced before dist_km existed must still work."""
    assert v._mrt_km({"dist_formatted": "1.3km"}) == pytest.approx(1.3)
    assert v._mrt_km({"dist_formatted": "400m"}) == pytest.approx(0.4)


def test_mrt_km_treats_zero_as_a_real_distance():
    """
    A block on top of an exit has dist_km == 0.0. A truthiness check would read
    that as missing and substitute the island-wide median instead.
    """
    assert v._mrt_km({"dist_km": 0.0, "dist_formatted": "0m"}) == 0.0


@pytest.mark.parametrize("row", [
    {}, {"dist_formatted": "N/A"}, {"dist_km": None, "dist_formatted": "N/A"},
])
def test_mrt_km_falls_back_to_island_median(row):
    assert v._mrt_km(row) == v.MRT_FALLBACK_KM


# ---------------------------------------------------------------------------
# Forecast adjustment -- parity with app.js getForecastAdjustment
# ---------------------------------------------------------------------------
@needs_model
def test_historical_year_uses_pure_xgboost():
    adj = v._forecast_adjustment(2019, 9)
    assert adj["mode"] == "historical"
    assert adj["growth_factor"] == 1.0
    assert adj["model_year"] == 2019      # not clamped to the cutoff


@needs_model
def test_cutoff_year_is_comparable_mode():
    _, scaler_meta, _, _ = v._model()
    cutoff = scaler_meta["latest_complete_year"]
    adj = v._forecast_adjustment(cutoff, 9)
    assert adj["mode"] == "comparable"
    assert adj["growth_factor"] == 1.0


@needs_model
@pytest.mark.parametrize("year,month", [(2026, 9), (2028, 1), (2030, 12)])
def test_forward_projection_matches_app_js_formula(year, month):
    """
    app.js measures elapsed time from the END of the cutoff year:
        yearsProjected = max(0, (Y - cutoff - 1) + m/12)
    Measuring from the start would add a spurious extra year to every forecast.
    """
    _, scaler_meta, _, _ = v._model()
    cutoff = scaler_meta["latest_complete_year"]
    growth = scaler_meta["annual_growth"]
    adj = v._forecast_adjustment(year, month)

    expected_years = max(0.0, (year - cutoff - 1) + month / 12)
    assert adj["years_projected"] == pytest.approx(expected_years)
    assert adj["growth_factor"] == pytest.approx(math.pow(1 + growth, expected_years))
    assert adj["mode"] == "forward"
    # Projections feed a neutral month so December and the following January
    # do not differ by ~8%, which reads as a price cliff.
    assert adj["model_month"] == v.NEUTRAL_MONTH
    assert adj["model_year"] == cutoff


# ---------------------------------------------------------------------------
# Model metadata comes from the artefacts, never hardcoded
# ---------------------------------------------------------------------------
@needs_model
def test_mape_is_read_from_metrics_not_the_stale_constant():
    """
    app.js overwrites its own hardcoded 7.22% from metrics.json on load. This
    port must do the same; the published figure is 4.63%.
    """
    assert v._mape_hdb != v.FALLBACK_MAPE_HDB
    assert 0.0 < v._mape_hdb < 0.10


@needs_model
def test_feature_order_comes_from_the_scaler():
    _, scaler_meta, feature_names, _ = v._model()
    assert feature_names == scaler_meta["feature_names"]
    assert len(feature_names) == len(scaler_meta["scale"])


# ---------------------------------------------------------------------------
# Valuation node
# ---------------------------------------------------------------------------
@needs_model
def test_full_row_assumes_nothing():
    state = _value([_flat()])
    val = state.enriched_flats[0]["xgb_valuation"]
    assert val["assumed_fields"] == []
    assert val["inputs"]["floor_area_sqm"] == 105.0
    assert val["inputs"]["storey_avg"] == 11.0
    assert val["inputs"]["flat_model"] == "Improved"


@needs_model
def test_missing_columns_are_reported_not_hidden():
    sparse = _flat(floor_area_sqm=None, storey_range=None,
                   flat_model=None, lease_commence_date=None)
    val = _value([sparse]).enriched_flats[0]["xgb_valuation"]
    assert set(val["assumed_fields"]) == {
        "floor_area_sqm", "storey_range", "flat_model", "lease_commence_date"
    }


@needs_model
def test_real_features_differ_materially_from_fallbacks():
    """
    The whole reason tools select these columns: pricing a real flat as a
    generic one was measured at ~10% error, worse than the model's own MAPE.
    """
    real = _value([_flat()]).enriched_flats[0]["xgb_valuation"]["estimated_price"]
    generic = _value([_flat(
        floor_area_sqm=None, storey_range=None,
        flat_model=None, lease_commence_date=None,
    )]).enriched_flats[0]["xgb_valuation"]["estimated_price"]
    assert abs(real - generic) / real > 0.02


@needs_model
def test_same_year_sale_gets_a_value_gap():
    val = _value([_flat(month="2026-03")], year=2026).enriched_flats[0]["xgb_valuation"]
    assert val["comparable_to_listed"] is True
    assert isinstance(val["listed_vs_estimate_pct"], float)


@needs_model
def test_older_sale_is_not_reported_as_a_bargain():
    """
    A 1998 sale against a 2026 valuation measures 28 years of market growth,
    not mispricing. The gap must be withheld so the summary cannot present it
    as a discount.
    """
    val = _value([_flat(month="1998-07", resale_price=250000)],
                 year=2026).enriched_flats[0]["xgb_valuation"]
    assert val["comparable_to_listed"] is False
    assert "listed_vs_estimate_pct" not in val
    assert val["listed_sale_year"] == 1998


@needs_model
def test_estimate_range_brackets_the_estimate():
    val = _value([_flat()]).enriched_flats[0]["xgb_valuation"]
    assert val["range_low"] < val["estimated_price"] < val["range_high"]
    assert val["mape_pct"] == pytest.approx(v._mape_hdb * 100, abs=0.01)


@needs_model
def test_valuation_summary_aggregates():
    state = _value([_flat(block="1"), _flat(block="2", floor_area_sqm=120.0)])
    s = state.valuation_summary
    assert s is not None
    assert s["flats_valued"] == 2 and s["flats_total"] == 2
    assert s["min_estimate"] <= s["median_estimate"] <= s["max_estimate"]


@needs_model
def test_unparseable_row_does_not_abort_the_batch():
    """One bad row must not cost the other valuations."""
    state = _value([_flat(block="ok"), _flat(block="bad", town=None, flat_type=None)])
    vals = [f["xgb_valuation"] for f in state.enriched_flats]
    assert vals[0] is not None
    assert state.valuation_summary is not None
    assert state.valuation_summary["flats_valued"] >= 1


def test_empty_state_is_safe():
    state = _value([])
    assert state.enriched_flats == []
    assert state.valuation_summary is None
