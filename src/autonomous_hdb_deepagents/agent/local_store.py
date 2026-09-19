"""
local_store.py
--------------
The data backend for the three tools the pipeline calls. Reads the seed CSVs
in db/init/data/ directly -- there is no database.

  * `list-hdb-flats`    -> SQLite query over the seed CSVs
  * `get-mrt-towns`     -> SQLite query over mrt_to_hdb_town.csv
  * `geospatial-query`  -> brute-force distance scan in Python

SQLite is standard library, keeps the SQL semantics the tools were written with
(ILIKE -> LIKE, the flat_type REPLACE/LOWER comparison) and indexes the
985k-row resale table.

Distances use an equirectangular approximation, valid near Singapore's 1.35 N:
against haversine over 2,000 real HDB blocks the worst-case difference is 7.9 m,
and the nearest station differs only for near-ties.

The in-memory database is built once on first use (~4 s for 985k rows) and
reused for the process lifetime.

Set HDB_DATA_DIR to point at a different seed-data directory.
"""

import csv
import glob
import io
import math
import re
import os
import sqlite3
import threading
import time
from typing import Optional

from autonomous_hdb_deepagents.agent import config  # noqa: F401  (loads .env)

# Singapore sits near 1.35 N; these convert degrees to km. Same constants the
# sibling repo's pipeline_common uses.
KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", ".."))
DEFAULT_DATA_DIR = os.path.join(_REPO_ROOT, "db", "init", "data")

# Globbed rather than listed, so a refresh that adds a new year is picked up
# without touching this file. The 1990-2014 vintages have no remaining_lease
# column; DictReader yields None, handled per row below.
RESALE_GLOB = "resale_flat_price_*.csv"

_conn: Optional[sqlite3.Connection] = None
_mrt_exits = None
_parks = None
_schools = None
_lock = threading.Lock()


def _data_dir() -> str:
    return os.environ.get("HDB_DATA_DIR") or DEFAULT_DATA_DIR


def _read_csv(path: str):
    with io.open(path, encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_WKT_POINT = re.compile(
    r"POINT\s*\(\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*\)", re.IGNORECASE
)


def _row_coords(row):
    """
    Coordinates from either lat/lon columns or a WKT geom_4326 point.

    mrt_exits.csv and hdb_property_info.csv carry lat/lon; sg_parks.csv carries
    `POINT (lon lat)` in geom_4326 -- note the WKT order is lon-first. Rows
    with neither are skipped.
    """
    lat, lon = _to_float(row.get("lat")), _to_float(row.get("lon"))
    if lat is not None and lon is not None:
        return lat, lon
    m = _WKT_POINT.search((row.get("geom_4326") or "").strip())
    if m:
        return float(m.group(2)), float(m.group(1))
    return None, None


def _load_points(filename: str, name_key: str, extra_keys=()):
    """
    Read a CSV into [(attrs, lat, lon)], skipping rows without coordinates.

    Rows sharing a name and position are collapsed: duplicates would
    double-count against walkability_score's 5-school cap and list the same
    place twice in nearby_parks / nearby_schools.
    """
    path = os.path.join(_data_dir(), filename)
    out = []
    if not os.path.isfile(path):
        print(f"[LOCAL] {filename} not found -- that layer will return nothing")
        return out
    skipped = 0
    seen = set()
    duplicates = 0
    for row in _read_csv(path):
        lat, lon = _row_coords(row)
        if lat is None or lon is None:
            skipped += 1
            continue
        name = (row.get(name_key) or "").strip()
        key = (name, round(lat, 7), round(lon, 7))
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        attrs = {"name": name}
        for k in extra_keys:
            attrs[k] = (row.get(k) or "").strip()
        out.append((attrs, lat, lon))
    notes = []
    if skipped:
        notes.append(f"{skipped} without coordinates")
    if duplicates:
        notes.append(f"{duplicates} duplicates")
    if notes:
        print(f"[LOCAL] {filename}: {', '.join(notes)} (skipped)")
    return out


def _build() -> None:
    """Build the SQLite database and point lists. Called once, under lock."""
    global _conn, _mrt_exits, _parks, _schools

    data_dir = _data_dir()
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Seed data directory not found: {data_dir}. "
            "Set HDB_DATA_DIR to the folder holding the seed CSVs."
        )

    started = time.time()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE resale (
            month TEXT, town TEXT, flat_type TEXT, block TEXT, street_name TEXT,
            storey_range TEXT, floor_area_sqm REAL, flat_model TEXT,
            lease_commence_date INTEGER, remaining_lease TEXT, resale_price REAL,
            -- Generated, not inserted: mirror the normalisations
            -- list_hdb_flats applies at query time (UPPER(town),
            -- REPLACE(LOWER(flat_type), ' ', '')) so an exact match against
            -- these columns can use an index -- see idx_resale_norm below.
            town_norm TEXT GENERATED ALWAYS AS (UPPER(town)) STORED,
            flat_type_norm TEXT
                GENERATED ALWAYS AS (REPLACE(LOWER(flat_type), ' ', '')) STORED
        )"""
    )

    total = 0
    resale_paths = sorted(glob.glob(os.path.join(data_dir, RESALE_GLOB)))
    if not resale_paths:
        raise FileNotFoundError(
            f"No {RESALE_GLOB} files in {data_dir}. The agent has no resale data."
        )
    for path in resale_paths:
        batch = [
            (
                r.get("month"), r.get("town"), r.get("flat_type"), r.get("block"),
                r.get("street_name"), r.get("storey_range"),
                _to_float(r.get("floor_area_sqm")), r.get("flat_model"),
                r.get("lease_commence_date") or None,
                r.get("remaining_lease") or None,
                _to_float(r.get("resale_price")),
            )
            for r in _read_csv(path)
        ]
        # Named columns, not bare VALUES(...): town_norm/flat_type_norm are
        # generated, so the positional slot count no longer matches the
        # table's column count.
        conn.executemany(
            """INSERT INTO resale (
                month, town, flat_type, block, street_name, storey_range,
                floor_area_sqm, flat_model, lease_commence_date,
                remaining_lease, resale_price
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            batch,
        )
        total += len(batch)

    conn.execute("CREATE INDEX idx_resale ON resale (town, flat_type, month DESC)")
    # Fast path for list_hdb_flats: an exact match on the normalised columns
    # (what every real caller passes -- mrt_resolve_node and intent_node both
    # produce a canonical, uppercased town) can use this index. The original
    # UPPER(town) LIKE '%...%' scan still runs as a fallback for genuine
    # fragments, which this index cannot serve.
    conn.execute(
        "CREATE INDEX idx_resale_norm ON resale (town_norm, flat_type_norm, month DESC)"
    )

    # Block coordinates, so list-hdb-flats can return lat/lon like the SQL tool.
    conn.execute(
        "CREATE TABLE property (blk_no TEXT, street TEXT, lat REAL, lon REAL)"
    )
    prop_path = os.path.join(data_dir, "hdb_property_info.csv")
    if os.path.isfile(prop_path):
        seen = set()
        rows = []
        for r in _read_csv(prop_path):
            key = ((r.get("blk_no") or "").strip(), (r.get("street") or "").strip())
            if key in seen:
                continue
            lat, lon = _to_float(r.get("lat")), _to_float(r.get("lon"))
            if lat is None or lon is None:
                continue
            seen.add(key)
            rows.append((key[0], key[1], lat, lon))
        conn.executemany("INSERT INTO property VALUES (?,?,?,?)", rows)
    conn.execute("CREATE INDEX idx_property ON property (blk_no, street)")

    # MRT -> town mapping.
    conn.execute(
        """CREATE TABLE mrt_to_hdb_town (
            station_name TEXT, town TEXT, num_blocks INTEGER, min_dist_m REAL
        )"""
    )
    mtt_path = os.path.join(data_dir, "mrt_to_hdb_town.csv")
    if os.path.isfile(mtt_path):
        conn.executemany(
            "INSERT INTO mrt_to_hdb_town VALUES (?,?,?,?)",
            [
                (
                    r.get("station_name"), r.get("town"),
                    int(_to_float(r.get("num_blocks")) or 0),
                    _to_float(r.get("min_dist_m")),
                )
                for r in _read_csv(mtt_path)
            ],
        )
    conn.commit()

    _mrt_exits = _load_points("mrt_exits.csv", "station_name", ("exit_code",))
    _parks = _load_points("sg_parks.csv", "name", ("objectid",))
    _schools = _load_points("sg_schools.csv", "school_name", ("address",))
    _conn = conn

    print(
        f"[LOCAL] Ready in {time.time() - started:.1f}s - "
        f"{total:,} resale rows, {len(_mrt_exits)} MRT exits, "
        f"{len(_parks)} parks, {len(_schools)} schools"
    )


def _ensure() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        with _lock:
            if _conn is None:
                _build()
    # _build() either raises or sets _conn to a real Connection before
    # returning; this asserts that contract rather than letting a violation
    # of it surface later as a confusing AttributeError on None.
    assert _conn is not None
    return _conn


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Equirectangular distance in km.

    The longitude scale is taken at the midpoint latitude so the function is
    symmetric. Accuracy against haversine for a block and its nearest MRT exit
    is 7.9 m worst case; error grows with separation (~97 m at 17 km), so this
    ranks nearby points rather than measuring long distances.
    """
    dy = (lat2 - lat1) * KM_PER_DEG_LAT
    dx = (lon2 - lon1) * KM_PER_DEG_LON * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


# ---------------------------------------------------------------------------
# Tool implementations -- signatures mirror the tool parameters the nodes pass
# ---------------------------------------------------------------------------
_SELECT = """SELECT r.town, r.block, r.street_name, r.flat_type, r.resale_price,
                    r.month, r.storey_range, r.floor_area_sqm, r.flat_model,
                    r.lease_commence_date, p.lat, p.lon
             FROM resale r
             LEFT JOIN property p ON r.block = p.blk_no AND r.street_name = p.street
             WHERE 1=1"""


def _list_hdb_flats_query(town_clause, town_param, max_price, flat_type, limit):
    """Shared price/flat_type/order-by clauses for both matching strategies."""
    sql = [_SELECT]
    params = []
    if town_clause:
        sql.append(town_clause)
        params.append(town_param)
    if max_price is not None:
        sql.append("AND r.resale_price <= ?")
        params.append(float(max_price))
    if flat_type:
        sql.append(
            "AND REPLACE(LOWER(r.flat_type),' ','') = REPLACE(LOWER(?),' ','')"
        )
        params.append(str(flat_type))
    sql.append("ORDER BY r.month DESC LIMIT ?")
    params.append(int(limit))
    return " ".join(sql), params


def list_hdb_flats(town=None, max_price=None, flat_type=None, limit: int = 30):
    """
    Every real caller (mrt_resolve_node's TOWN_CODE_MAP, intent_node's
    upper-cased LLM extraction) passes a canonical, full town name, so try
    that as an exact match against town_norm first -- idx_resale_norm serves
    it directly, versus a ~985k-row scan for the UPPER(town) LIKE '%...%'
    match below. That scan still runs, but only as a fallback for a genuine
    fragment (e.g. "BISH"), which an exact match can't find and which the
    tool has always supported (test_list_hdb_flats_town_is_a_partial_match).
    """
    conn = _ensure()

    if town:
        sql, params = _list_hdb_flats_query(
            "AND r.town_norm = ?", str(town).upper(), max_price, flat_type, limit
        )
        rows = conn.execute(sql, params).fetchall()
        if rows:
            return [dict(r) for r in rows]

    sql, params = _list_hdb_flats_query(
        "AND UPPER(r.town) LIKE ?" if town else None,
        f"%{str(town).upper()}%" if town else None,
        max_price, flat_type, limit,
    )
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_mrt_towns(mrt_station: str, limit: int = 5):
    conn = _ensure()
    rows = conn.execute(
        """SELECT station_name, town, num_blocks, min_dist_m
           FROM mrt_to_hdb_town
           WHERE UPPER(station_name) LIKE ?
           ORDER BY min_dist_m ASC LIMIT ?""",
        (f"%{str(mrt_station).upper()}%", int(limit)),
    ).fetchall()
    return [dict(r) for r in rows]


def geospatial_query(mode: str, lat: float, lon: float, radius: float = 500.0):
    """
    Mirrors the geospatial-query tool: rows of
    {qtype, label, info, metric, dist_m}, ordered by distance.

    dist_m is returned in metres, tagged with "dist_unit": "m" so mrt_node
    never has to guess the unit.
    """
    _ensure()
    lat, lon, radius = float(lat), float(lon), float(radius or 500.0)

    if mode == "nearest_mrt":
        if not _mrt_exits:
            return []
        attrs, mlat, mlon = min(
            _mrt_exits, key=lambda e: distance_km(lat, lon, e[1], e[2])
        )
        return [{
            "qtype": "nearest_mrt",
            "label": attrs["name"],
            "info": f"Exit: {attrs.get('exit_code', '')}",
            "metric": None,
            "dist_m": round(distance_km(lat, lon, mlat, mlon) * 1000, 2),
            "dist_unit": "m",
        }]

    if mode in ("nearby_parks", "nearby_schools"):
        points = _parks if mode == "nearby_parks" else _schools
        label_extra = "objectid" if mode == "nearby_parks" else "address"
        out = []
        for attrs, plat, plon in points or []:
            d_m = distance_km(lat, lon, plat, plon) * 1000
            if d_m <= radius:
                info = (
                    f"Park ID: {attrs.get('objectid', '')}"
                    if mode == "nearby_parks" else attrs.get(label_extra, "")
                )
                out.append({
                    "qtype": mode, "label": attrs["name"], "info": info,
                    "metric": None, "dist_m": round(d_m, 2), "dist_unit": "m",
                })
        out.sort(key=lambda r: r["dist_m"])
        return out[:50]

    if mode == "walkability_score":
        # Same weighting as the SQL: 50 for an MRT exit within 400m, then
        # 5 points per school within 800m and per park within 500m, capped at 5.
        near_mrt = any(
            distance_km(lat, lon, e[1], e[2]) * 1000 <= 400 for e in _mrt_exits or []
        )
        n_schools = sum(
            1 for s in _schools or [] if distance_km(lat, lon, s[1], s[2]) * 1000 <= 800
        )
        n_parks = sum(
            1 for p in _parks or [] if distance_km(lat, lon, p[1], p[2]) * 1000 <= 500
        )
        score = (50 if near_mrt else 0) + min(n_schools, 5) * 5 + min(n_parks, 5) * 5
        return [{
            "qtype": "walkability_score", "label": "Walk Score",
            "info": "Amenities Proximity", "metric": float(score),
            "dist_m": 0.0, "dist_unit": "m",
        }]

    return []
