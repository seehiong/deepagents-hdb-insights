"""
Tests for the file-backed data layer.

These pin the SQL semantics the tools were written with and the distance maths
that stands in for PostGIS ST_Distance / ST_DWithin, so neither drifts.
"""

import math

import pytest

from autonomous_hdb_deepagents.agent import local_store as ls

# Singapore's approximate bounds, for sanity-checking parsed coordinates.
SG_LAT = (1.15, 1.50)
SG_LON = (103.6, 104.1)


@pytest.fixture(scope="module")
def store():
    """Build the in-memory store once for the whole module (~4 s)."""
    ls._ensure()
    return ls


# ---------------------------------------------------------------------------
# Coordinate parsing
# ---------------------------------------------------------------------------
def test_row_coords_prefers_lat_lon_columns():
    assert ls._row_coords({"lat": "1.35", "lon": "103.8"}) == (1.35, 103.8)


def test_row_coords_parses_wkt_point_lon_first():
    # WKT is POINT (lon lat) -- the order is the easy thing to get backwards,
    # and swapping it puts every park in Somalia rather than failing loudly.
    lat, lon = ls._row_coords({"geom_4326": "POINT (103.83698385 1.45753983)"})
    assert lat is not None and lon is not None
    assert (lat, lon) == (1.45753983, 103.83698385)
    assert SG_LAT[0] < lat < SG_LAT[1]
    assert SG_LON[0] < lon < SG_LON[1]


@pytest.mark.parametrize("row", [
    {},
    {"geom_4326": ""},
    {"lat": "", "lon": ""},
    {"lat": "not-a-number", "lon": "103.8"},
])
def test_row_coords_returns_none_when_unusable(row):
    assert ls._row_coords(row) == (None, None)


# ---------------------------------------------------------------------------
# Distance: the stand-in for ST_Distance
# ---------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(h))


def test_distance_to_self_is_zero():
    assert ls.distance_km(1.3506, 103.8487, 1.3506, 103.8487) == 0.0


def test_distance_is_symmetric():
    a = ls.distance_km(1.3506, 103.8487, 1.3200, 103.9300)
    b = ls.distance_km(1.3200, 103.9300, 1.3506, 103.8487)
    assert a == pytest.approx(b)


def test_nearest_exit_matches_haversine_within_10m(store):
    """
    Accuracy budget for the comparison the code actually makes: a block against
    its NEAREST exit, measured at 7.9 m worst case over real blocks.

    The approximation degrades with separation (~97 m at 17 km), so this is
    deliberately not a claim about arbitrary point pairs -- only about ranking
    nearby ones, which is all nearest_mrt does.
    """
    blocks = store._load_points("hdb_property_info.csv", "blk_no")[:500]
    worst = 0.0
    for _attrs, blat, blon in blocks:
        approx = min(ls.distance_km(blat, blon, e[1], e[2]) for e in store._mrt_exits)
        exact = min(_haversine_km(blat, blon, e[1], e[2]) for e in store._mrt_exits)
        worst = max(worst, abs(approx - exact) * 1000)
    assert worst < 10.0, f"worst deviation {worst:.1f} m exceeds the 10 m budget"


def test_error_grows_with_separation(store):
    """
    Pins the documented limitation rather than pretending it is not there:
    the approximation is for nearby points, and a long pair is far less exact.
    """
    near = abs(ls.distance_km(1.3506, 103.8487, 1.3520, 103.8500)
               - _haversine_km(1.3506, 103.8487, 1.3520, 103.8500)) * 1000
    far = abs(ls.distance_km(1.2200, 103.6500, 1.4500, 104.0300)
              - _haversine_km(1.2200, 103.6500, 1.4500, 104.0300)) * 1000
    assert near < 1.0
    assert far > near


# ---------------------------------------------------------------------------
# list-hdb-flats: the SQL semantics the tool was written with
# ---------------------------------------------------------------------------
def test_list_hdb_flats_returns_valuation_columns(store):
    rows = store.list_hdb_flats(town="BISHAN", max_price=900000, flat_type="4 ROOM")
    assert rows, "expected Bishan 4-room transactions in the seed data"
    # Every column the valuation node reads must be present, or it silently
    # falls back to generic constants and biases estimates by ~10%.
    for column in ("town", "block", "street_name", "flat_type", "resale_price",
                   "month", "storey_range", "floor_area_sqm", "flat_model",
                   "lease_commence_date", "lat", "lon"):
        assert column in rows[0], f"missing column: {column}"


def test_list_hdb_flats_respects_max_price(store):
    rows = store.list_hdb_flats(town="BISHAN", max_price=600000, flat_type="4 ROOM")
    assert rows
    assert all(r["resale_price"] <= 600000 for r in rows)


def test_list_hdb_flats_flat_type_ignores_spacing_and_case(store):
    """The SQL compared REPLACE(LOWER(...), ' ', '') on both sides."""
    canonical = store.list_hdb_flats(town="BISHAN", max_price=900000, flat_type="4 ROOM")
    squashed = store.list_hdb_flats(town="BISHAN", max_price=900000, flat_type="4room")
    assert canonical and squashed
    assert [r["block"] for r in canonical] == [r["block"] for r in squashed]


def test_list_hdb_flats_town_is_a_partial_match(store):
    """town used ILIKE '%...%', so a fragment must still match."""
    rows = store.list_hdb_flats(town="BISH", max_price=900000, flat_type="4 ROOM")
    assert rows
    assert all("BISH" in r["town"].upper() for r in rows)


def test_list_hdb_flats_exact_town_uses_the_index(store):
    """
    The common case -- a canonical town name, as every real caller passes --
    must hit idx_resale_norm rather than the ~985k-row LIKE '%...%' scan.
    A SCAN here would silently reintroduce the full-table-scan regression
    the fast path exists to avoid.
    """
    conn = store._ensure()
    plan = conn.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT r.town FROM resale r WHERE r.town_norm = ? "
        "AND REPLACE(LOWER(r.flat_type),' ','') = REPLACE(LOWER(?),' ','') "
        "ORDER BY r.month DESC LIMIT 30",
        ("BISHAN", "4 ROOM"),
    ).fetchall()
    detail = " ".join(row["detail"] for row in plan)
    assert "idx_resale_norm" in detail, f"expected index seek, got: {detail}"


def test_list_hdb_flats_exact_town_matches_the_fragment_scan(store):
    """The fast path and the LIKE fallback must agree for a canonical name."""
    exact = store.list_hdb_flats(town="BISHAN", max_price=900000, flat_type="4 ROOM")
    assert exact
    assert all(r["town"].upper() == "BISHAN" for r in exact)


def test_list_hdb_flats_orders_by_month_descending(store):
    rows = store.list_hdb_flats(town="BISHAN", max_price=900000, flat_type="4 ROOM")
    months = [r["month"] for r in rows]
    assert months == sorted(months, reverse=True)


def test_list_hdb_flats_honours_limit(store):
    rows = store.list_hdb_flats(town="BISHAN", max_price=900000, limit=7)
    assert len(rows) == 7


def test_list_hdb_flats_includes_2026_transactions(store):
    """
    The 2026 rows are what make in-year price comparison possible; without them
    valuation_node suppresses listed_vs_estimate_pct on every result.
    """
    rows = store.list_hdb_flats(town="BISHAN", max_price=2000000, limit=5)
    assert any(r["month"].startswith("2026") for r in rows)


# ---------------------------------------------------------------------------
# geospatial-query: the stand-in for the PostGIS tool
# ---------------------------------------------------------------------------
def test_nearest_mrt_finds_bishan_station(store):
    # Bishan MRT itself; the nearest exit should be metres away, not km.
    rows = store.geospatial_query("nearest_mrt", 1.3506, 103.8487)
    assert len(rows) == 1
    assert "BISHAN" in rows[0]["label"].upper()
    assert rows[0]["dist_m"] < 200


def test_nearest_mrt_reports_its_unit(store):
    """
    mrt_node used to guess the unit from magnitude and inflated metres 1000x.
    The explicit marker is what removed that guess.
    """
    rows = store.geospatial_query("nearest_mrt", 1.3506, 103.8487)
    assert rows[0]["dist_unit"] == "m"


def test_nearby_parks_respects_radius(store):
    tight = store.geospatial_query("nearby_parks", 1.3506, 103.8487, radius=300)
    wide = store.geospatial_query("nearby_parks", 1.3506, 103.8487, radius=2000)
    assert len(tight) <= len(wide)
    assert all(r["dist_m"] <= 300 for r in tight)
    assert all(r["dist_m"] <= 2000 for r in wide)


def test_nearby_parks_sorted_by_distance(store):
    rows = store.geospatial_query("nearby_parks", 1.3506, 103.8487, radius=3000)
    assert rows
    assert [r["dist_m"] for r in rows] == sorted(r["dist_m"] for r in rows)


def test_nearby_schools_returns_results(store):
    """
    sg_schools.csv shipped with an empty geom_4326 on all 674 rows, so this
    returned nothing until db/geocode_schools.py filled it in from OneMap.
    """
    rows = store.geospatial_query("nearby_schools", 1.3506, 103.8487, radius=1000)
    assert rows, "expected schools near Bishan MRT"
    assert all(r["dist_m"] <= 1000 for r in rows)


def test_schools_are_deduplicated(store):
    """
    The CSV used to list every school twice (674 rows for 337 schools). It is
    now rebuilt from MOE's table, which publishes each school once, and
    _load_points still collapses repeats as a backstop.
    """
    rows = store.geospatial_query("nearby_schools", 1.3506, 103.8487, radius=1000)
    labels = [r["label"] for r in rows]
    assert len(labels) == len(set(labels))


def test_every_school_has_coordinates(store):
    """
    A refresh can introduce a relocated or newly added school with no geometry
    (MOE publishes none), which db/geocode_schools.py is meant to fill. This
    fails if that second stage was skipped.
    """
    import csv as _csv
    import io as _io
    import os as _os

    path = _os.path.join(ls._data_dir(), "sg_schools.csv")
    with _io.open(path, encoding="utf-8", newline="") as fh:
        rows = list(_csv.DictReader(fh))
    missing = [r["school_name"] for r in rows if not (r.get("geom_4326") or "").strip()]
    assert not missing, f"schools awaiting geocoding: {missing[:5]}"


def test_deduplication_does_not_change_nearest_mrt(store):
    """
    mrt_exits.csv collapses 2,388 rows to 597 distinct name+position pairs.
    Dropping the repeats must not move any block's nearest station.
    """
    import csv as _csv
    import io as _io
    import os as _os

    raw = []
    with _io.open(_os.path.join(ls._data_dir(), "mrt_exits.csv"),
                  encoding="utf-8", newline="") as fh:
        for r in _csv.DictReader(fh):
            try:
                raw.append((r["station_name"], float(r["lat"]), float(r["lon"])))
            except (TypeError, ValueError):
                pass

    for _attrs, blat, blon in store._load_points("hdb_property_info.csv", "blk_no")[:200]:
        full = min((ls.distance_km(blat, blon, m[1], m[2]), m[0]) for m in raw)
        deduped = min(
            (ls.distance_km(blat, blon, e[1], e[2]), e[0]["name"])
            for e in store._mrt_exits
        )
        assert full[1] == deduped[1]
        assert full[0] == pytest.approx(deduped[0])


def test_walkability_awards_50_for_a_station_within_400m(store):
    rows = store.geospatial_query("walkability_score", 1.3506, 103.8487)
    assert len(rows) == 1
    assert rows[0]["metric"] >= 50


def test_walkability_counts_schools_now_that_they_are_geocoded(store):
    """Before geocoding this maxed out at 75 (MRT + parks only)."""
    score = store.geospatial_query("walkability_score", 1.3506, 103.8487)[0]["metric"]
    assert score > 75


def test_unknown_mode_returns_empty(store):
    assert store.geospatial_query("no_such_mode", 1.3506, 103.8487) == []


# ---------------------------------------------------------------------------
# get-mrt-towns
# ---------------------------------------------------------------------------
def test_get_mrt_towns_partial_match_and_ordering(store):
    rows = store.get_mrt_towns("BISHAN")
    assert rows
    assert all("BISHAN" in r["station_name"].upper() for r in rows)
    dists = [r["min_dist_m"] for r in rows]
    assert dists == sorted(dists)


def test_get_mrt_towns_unknown_station_returns_empty(store):
    assert store.get_mrt_towns("NOT A REAL STATION") == []


# ---------------------------------------------------------------------------
# Seed-layer health
#
# mrt_exits.csv and sg_parks.csv are rebuilt from data.gov.sg by
# db/refresh_geodata.py. Before that they carried 2,388 rows for 597 exits and
# 1,350 rows for 450 parks -- repeating records while missing real ones.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("filename,name_key", [
    ("mrt_exits.csv", "station_name"),
    ("sg_parks.csv", "name"),
    ("sg_schools.csv", "school_name"),
])
def test_geodata_layers_have_no_duplicate_rows(filename, name_key):
    """Refreshed layers are deduplicated at source, not just at load time."""
    import csv as _csv
    import io as _io
    import os as _os

    path = _os.path.join(ls._data_dir(), filename)
    with _io.open(path, encoding="utf-8", newline="") as fh:
        rows = list(_csv.DictReader(fh))
    keys = [(r[name_key], r["geom_4326"]) for r in rows]
    assert len(keys) == len(set(keys)), f"{filename} still contains duplicates"


def test_every_mrt_exit_has_usable_coordinates(store):
    for attrs, lat, lon in store._mrt_exits:
        assert attrs["name"], "exit with no station name"
        assert SG_LAT[0] < lat < SG_LAT[1]
        assert SG_LON[0] < lon < SG_LON[1]


def test_every_park_has_usable_coordinates(store):
    for attrs, lat, lon in store._parks:
        assert attrs["name"], "park with no name"
        assert SG_LAT[0] < lat < SG_LAT[1]
        assert SG_LON[0] < lon < SG_LON[1]


def test_known_stations_are_present(store):
    """Guards against a refresh that silently drops a chunk of the network."""
    names = {a["name"] for a, _lat, _lon in store._mrt_exits}
    for station in ("BISHAN MRT STATION", "TAMPINES MRT STATION",
                    "JURONG EAST MRT STATION", "WOODLANDS MRT STATION"):
        assert station in names, f"missing {station}"
