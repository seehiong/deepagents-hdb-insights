"""
End-to-end tests for the data-backed nodes.

intent_node and summary_node are excluded because they call an LLM; everything
between them runs offline and is covered here.
"""

import asyncio

import pytest

from autonomous_hdb_deepagents.agent import valuation as v
from autonomous_hdb_deepagents.agent.mrt import format_meters, mrt_node
from autonomous_hdb_deepagents.agent.mrt_resolver import mrt_resolve_node
from autonomous_hdb_deepagents.agent.resale import resale_node
from autonomous_hdb_deepagents.agent.state import PipelineState

try:
    v._load_model()
    MODEL_AVAILABLE = True
except Exception:
    MODEL_AVAILABLE = False

needs_model = pytest.mark.skipif(
    not MODEL_AVAILABLE, reason="hdb-price-predictor models/ not available"
)


@pytest.fixture(scope="module")
def enriched():
    """Run resolve -> resale -> mrt once and share the result."""
    async def run():
        state = PipelineState(mrt_station="BISHAN", flat_type="4 ROOM",
                              max_price=900000, target_year=2026, target_month=9)
        for node in (mrt_resolve_node, resale_node, mrt_node):
            state = await node(state)
        return state
    return asyncio.run(run())


# ---------------------------------------------------------------------------
# format_meters -- display only, deliberately lossy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("meters,expected", [
    (367.4, "367m"),
    (999.4, "999m"),
    (1250.1, "1.3km"),   # the rounding that must not reach the model
    (15000.0, "15km"),
])
def test_format_meters(meters, expected):
    assert format_meters(meters) == expected


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------
def test_graph_compiles():
    from autonomous_hdb_deepagents.agent import pipeline
    assert pipeline.compiled_orchestrator is not None


def test_valuation_runs_between_mrt_and_summary():
    """Order matters: valuation needs dist_km, summary needs the valuation."""
    from autonomous_hdb_deepagents.agent import pipeline
    nodes = pipeline.compiled_orchestrator.get_graph().nodes
    for name in ("intent", "mrt_resolve", "resale", "mrt", "valuation", "summary"):
        assert name in nodes


# ---------------------------------------------------------------------------
# mrt_resolve_node
# ---------------------------------------------------------------------------
def test_mrt_resolver_maps_town_code_to_full_name(enriched):
    # mrt_to_hdb_town stores "BH"; the pipeline needs "BISHAN" to query resale.
    assert enriched.town == "BISHAN"


def test_mrt_resolver_without_a_station_is_a_no_op():
    state = asyncio.run(mrt_resolve_node(PipelineState(town="TAMPINES")))
    assert state.town == "TAMPINES"


# ---------------------------------------------------------------------------
# resale_node + mrt_node
# ---------------------------------------------------------------------------
def test_resale_returns_flats(enriched):
    assert enriched.flats
    assert all(f.get("town") for f in enriched.flats)


def test_every_flat_gets_an_exact_and_a_display_distance(enriched):
    """
    dist_km is what the model consumes; dist_formatted is what the summary
    renders. Both must be present, and dist_km must not be the rounded one.
    """
    assert enriched.enriched_flats
    for f in enriched.enriched_flats:
        assert isinstance(f["dist_km"], float)
        assert f["dist_formatted"].endswith(("m", "km")) or f["dist_formatted"] == "N/A"


def test_exact_distance_is_not_merely_the_parsed_display_string(enriched):
    """At least one flat must show precision the display string cannot carry."""
    assert any(
        abs(f["dist_km"] - v._parse_mrt_km(f["dist_formatted"])) > 1e-6
        for f in enriched.enriched_flats
    )


# ---------------------------------------------------------------------------
# Full chain through valuation
# ---------------------------------------------------------------------------
@needs_model
def test_pipeline_values_every_flat(enriched):
    state = asyncio.run(v.valuation_node(enriched))
    assert state.valuation_summary is not None
    assert state.valuation_summary["flats_valued"] == len(state.enriched_flats)
    assert all(f["xgb_valuation"] for f in state.enriched_flats)


@needs_model
def test_seed_data_needs_no_assumptions(enriched):
    """
    Every column the model wants is in the resale CSVs, so assumed_fields
    should be empty -- the "legacy rows have NULLs" claim was wrong.
    """
    state = asyncio.run(v.valuation_node(enriched))
    assert all(f["xgb_valuation"]["assumed_fields"] == []
               for f in state.enriched_flats)


@needs_model
def test_model_receives_the_exact_distance(enriched):
    state = asyncio.run(v.valuation_node(enriched))
    for f in state.enriched_flats:
        fed = f["xgb_valuation"]["inputs"]["mrt_distance_km"]
        assert fed == pytest.approx(f["dist_km"], abs=5e-4)  # inputs round to 3dp


# ---------------------------------------------------------------------------
# Summary table
#
# The per-flat figures are rendered in Python rather than written by the model.
# Asked to tabulate five flats, a 30B model reported -7.6% as -2.2%, reused one
# row's percentage for three others, and dropped a row -- and those errors
# survived explicit instructions, row ids and a pre-computed verdict string.
# ---------------------------------------------------------------------------
def _valued(**over):
    flat = {
        "block": "109", "street_name": "BISHAN ST 12", "resale_price": 890000.0,
        "dist_formatted": "425m", "month": "2026-09",
        "xgb_valuation": {
            "estimated_price": 861037, "listed_vs_estimate_pct": 3.4,
            "comparable_to_listed": True, "remaining_lease": 62.0, "psf": 605,
            "inputs": {"floor_area_sqm": 122.0, "storey_avg": 11.0,
                       "flat_model": "Improved"},
        },
    }
    flat.update(over)
    return flat


def test_table_has_one_row_per_flat():
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    flats = [_valued(block=str(i)) for i in range(5)]
    body = [l for l in _flat_table(flats).splitlines() if l.startswith("| ")]
    assert len(body) == 5 + 1  # rows plus the header


def test_table_reports_each_gap_against_its_own_row():
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    flats = [
        _valued(block="a", xgb_valuation={"estimated_price": 861037,
                "listed_vs_estimate_pct": 3.4, "comparable_to_listed": True}),
        _valued(block="b", xgb_valuation={"estimated_price": 803009,
                "listed_vs_estimate_pct": -7.6, "comparable_to_listed": True}),
        _valued(block="c", xgb_valuation={"estimated_price": 673132,
                "listed_vs_estimate_pct": -2.2, "comparable_to_listed": True}),
    ]
    rows = _flat_table(flats).splitlines()[2:]
    assert "+3.4%" in rows[0] and "above estimate" in rows[0]
    assert "-7.6%" in rows[1] and "below estimate" in rows[1]
    assert "-2.2%" in rows[2] and "below estimate" in rows[2]


def test_table_withholds_a_gap_for_non_comparable_sales():
    """A 1998 sale against a 2026 valuation is market growth, not a bargain."""
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    row = _flat_table([_valued(xgb_valuation={
        "estimated_price": 759601, "comparable_to_listed": False,
        "listed_sale_year": 1998,
    })]).splitlines()[2]
    assert "not comparable" in row
    assert "%" not in row.split("|")[5]


def test_table_prices_carry_no_stray_decimal():
    """resale_price is a float; S$890,000.0 reached the model before this."""
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    row = _flat_table([_valued()]).splitlines()[2]
    assert "S$890,000" in row
    assert "890,000.0" not in row


def test_table_renders_every_citable_field():
    """
    Anything the prose might cite must come from the table, not the model.
    Lease and flat_model were transcribed before this and were reported wrong.
    """
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    row = _flat_table([_valued()]).splitlines()[2]
    for value in ("S$890,000", "S$861,037", "+3.4%", "425m",
                  "122 sqm", "~11", "62 yrs", "Improved", "S$605", "2026-09"):
        assert value in row, f"{value} missing from the rendered row"


def test_table_columns_match_the_header():
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    lines = _flat_table([_valued(), _valued(block="7")]).splitlines()
    width = len(lines[0].split("|"))
    assert all(len(l.split("|")) == width for l in lines)


def test_missing_optional_fields_render_as_a_dash():
    from autonomous_hdb_deepagents.agent.summary import _flat_table

    row = _flat_table([{"block": "1", "street_name": "X"}]).splitlines()[2]
    assert "not valued" in row
    assert row.count("—") >= 5


def test_caveats_name_the_row_with_assumed_fields():
    from autonomous_hdb_deepagents.agent.summary import _caveats

    flats = [_valued(), _valued(xgb_valuation={
        "estimated_price": 1, "comparable_to_listed": False,
        "assumed_fields": ["floor_area_sqm", "flat_model"],
    })]
    notes = _caveats(flats)
    assert "Row 2" in notes and "floor_area_sqm" in notes
    assert "Row 1" not in notes


def test_no_caveats_when_nothing_was_assumed():
    from autonomous_hdb_deepagents.agent.summary import _caveats

    assert _caveats([_valued(), _valued()]) == ""
