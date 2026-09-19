#!/usr/bin/env python
"""
refresh_geodata.py
------------------
Rebuild mrt_exits.csv, sg_parks.csv and sg_schools.csv from data.gov.sg.

Each layer is small and fully published, so it is replaced rather than topped
up.

Unlike the resale and schools stages, this rebuilds each file from the
authoritative source rather than topping it up: these layers are small, and the
published dataset is the whole truth for them.

  mrt_exits.csv    LTA MRT Station Exit (GEOJSON)  d_b39d3a0871985372d7e1637193335da5
  sg_parks.csv     NParks Parks                    d_0542d48f0991541706b58059381a6eca
  sg_schools.csv   MOE General information of schools
                                                  d_688b934f82c1059ed0a6993d2a829089

The first two are file datasets reached through poll-download; the schools
table answers on datastore_search instead. Which endpoint applies is a property
of the dataset, not a choice.

MOE publishes no coordinates, so schools keep the geom_4326 that
db/geocode_schools.py resolved from OneMap: a refresh carries existing
coordinates across by postal code and leaves genuinely new schools blank for
the schools stage to fill. Running `refresh_data.py --apply` does both in
order.

Usage:
    python db/refresh_geodata.py                   # dry run: compare to current
    python db/refresh_geodata.py --apply           # rebuild every layer
    python db/refresh_geodata.py --apply schools   # one layer only

Column layouts are preserved exactly, including the SVY21 `geom_3414` and
`x`/`y` columns, so agent/local_store.py reads the result with no code change.

Safety: a rebuild that would drop more than 20% of the current distinct rows is
refused unless --force is given, so an upstream outage returning a near-empty
layer cannot quietly gut the data.
"""

import argparse
import csv
import io
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datagov  # noqa: E402
import _env  # noqa: F401,E402  (loads .env)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "init", "data")

# Singapore's bounds; anything outside is a bad record, not a surprising one.
SG_LAT = (1.15, 1.50)
SG_LON = (103.6, 104.1)

# Refuse a rebuild that loses more than this share of the current distinct rows.
SHRINK_LIMIT = 0.20


def _in_singapore(lon, lat) -> bool:
    return SG_LAT[0] <= lat <= SG_LAT[1] and SG_LON[0] <= lon <= SG_LON[1]


def _wkt(lon, lat) -> str:
    return f"POINT ({lon} {lat})"


def _coord_key(wkt: str):
    """
    Round a POINT WKT to ~1 m so two spellings of the same place match.

    A feature can appear at different precisions, so comparing the strings
    would count one place as several.
    """
    nums = re.findall(r"-?\d+(?:\.\d+)?", wkt or "")
    if len(nums) < 2:
        return wkt or ""
    return (round(float(nums[0]), 5), round(float(nums[1]), 5))


def _read_existing(path: str):
    if not os.path.isfile(path):
        return [], []
    with io.open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return (reader.fieldnames or []), list(reader)


# ---------------------------------------------------------------------------
# Layer definitions
# ---------------------------------------------------------------------------
def build_mrt_rows(geojson):
    """LTA MRT Station Exits -> mrt_exits.csv rows."""
    rows, skipped = [], 0
    for feature in geojson.get("features") or []:
        attrs = datagov.feature_attributes(feature)
        point = datagov.feature_point(feature.get("geometry"))
        if not point:
            skipped += 1
            continue
        lon, lat = point
        if not _in_singapore(lon, lat):
            skipped += 1
            continue
        rows.append({
            "objectid": attrs.get("OBJECTID", ""),
            "station_name": (attrs.get("STATION_NA") or "").strip().upper(),
            "exit_code": (attrs.get("EXIT_CODE") or "").strip(),
            "inc_crc": attrs.get("INC_CRC", ""),
            "updated_at": attrs.get("FMEL_UPD_D", ""),
            "lon": lon,
            "lat": lat,
            "geom_4326": _wkt(lon, lat),
            # No SVY21 in this layer; nothing reads geom_3414.
            "geom_3414": "",
        })
    return rows, skipped


def build_parks_rows(geojson):
    """NParks Parks -> sg_parks.csv rows."""
    rows, skipped = [], 0
    for feature in geojson.get("features") or []:
        attrs = datagov.feature_attributes(feature)
        point = datagov.feature_point(feature.get("geometry"))
        if not point:
            skipped += 1
            continue
        lon, lat = point
        if not _in_singapore(lon, lat):
            skipped += 1
            continue
        # This layer publishes SVY21 as X / Y, which is what geom_3414 holds.
        x, y = attrs.get("X", ""), attrs.get("Y", "")
        rows.append({
            "objectid": attrs.get("OBJECTID", ""),
            "name": (attrs.get("NAME") or "").strip().upper(),
            "inc_crc": attrs.get("INC_CRC", ""),
            "updated_at": attrs.get("FMEL_UPD_D", ""),
            "geom_4326": _wkt(lon, lat),
            "geom_3414": _wkt(x, y) if x and y else "",
            "x": x,
            "y": y,
        })
    return rows, skipped


def build_schools_rows(records, existing_rows):
    """
    MOE General information of schools -> sg_schools.csv rows.

    This is a datastore table, so `records` are plain dicts rather than GeoJSON
    features. MOE publishes no coordinates, so geom_4326 is carried over from
    the current file by postal code; a school MOE has added arrives with an
    empty geometry, which db/geocode_schools.py then fills from OneMap.
    """
    # postal code -> already-resolved geometry
    known = {}
    for row in existing_rows:
        postal = (row.get("postal_code") or "").strip().zfill(6)
        geom = (row.get("geom_4326") or "").strip()
        if postal and geom:
            known.setdefault(postal, (geom, (row.get("geom_3414") or "").strip()))

    rows, carried, fresh = [], 0, 0
    for rec in records:
        postal = str(rec.get("postal_code") or "").strip()
        geom_4326, geom_3414 = known.get(postal.zfill(6), ("", ""))
        if geom_4326:
            carried += 1
        else:
            fresh += 1
        row = {k: ("" if rec.get(k) is None else str(rec.get(k)))
               for k in SCHOOL_FIELDS if k not in ("geom_4326", "geom_3414")}
        row["postal_code"] = postal
        row["geom_4326"] = geom_4326
        row["geom_3414"] = geom_3414
        rows.append(row)

    if fresh:
        print(f"         : {carried:,} coordinates carried over, "
              f"{fresh:,} need geocoding (run the schools stage)")
    return rows, 0


# Column order of sg_schools.csv. MOE's table supplies every field except the
# two geometry columns, which this project adds.
SCHOOL_FIELDS = [
    "school_name", "url_address", "address", "postal_code",
    "telephone_no", "telephone_no_2", "fax_no", "fax_no_2", "email_address",
    "mrt_desc", "bus_desc", "principal_name",
    "first_vp_name", "second_vp_name", "third_vp_name",
    "fourth_vp_name", "fifth_vp_name", "sixth_vp_name",
    "dgp_code", "zone_code", "type_code", "nature_code", "session_code",
    "mainlevel_code", "sap_ind", "autonomous_ind", "gifted_ind", "ip_ind",
    "mothertongue1_code", "mothertongue2_code", "mothertongue3_code",
    "geom_4326", "geom_3414",
]


LAYERS = {
    "mrt": {
        "csv": "mrt_exits.csv",
        "resource_id": "d_b39d3a0871985372d7e1637193335da5",
        "label": "LTA MRT Station Exits",
        "build": build_mrt_rows,
        "key": lambda r: (r["station_name"], r["exit_code"], _coord_key(r["geom_4326"])),
        "fields": ["objectid", "station_name", "exit_code", "inc_crc",
                   "updated_at", "lon", "lat", "geom_4326", "geom_3414"],
        "name_field": "station_name",
    },
    "parks": {
        "csv": "sg_parks.csv",
        "resource_id": "d_0542d48f0991541706b58059381a6eca",
        "label": "NParks Parks",
        "build": build_parks_rows,
        "key": lambda r: (r["name"], _coord_key(r["geom_4326"])),
        "fields": ["objectid", "name", "inc_crc", "updated_at",
                   "geom_4326", "geom_3414", "x", "y"],
        "name_field": "name",
    },
    "schools": {
        "csv": "sg_schools.csv",
        "resource_id": "d_688b934f82c1059ed0a6993d2a829089",
        "label": "MOE General information of schools",
        "build": build_schools_rows,
        # A datastore table, not a file dataset.
        "kind": "datastore",
        # Keyed on name + postal: the file has no id, and two schools can share
        # a campus postal code.
        "key": lambda r: (r["school_name"], (r.get("postal_code") or "").zfill(6)),
        "fields": SCHOOL_FIELDS,
        "name_field": "school_name",
    },
}


def refresh(layer_name: str, apply: bool, force: bool) -> int:
    spec = LAYERS[layer_name]
    path = os.path.join(DATA_DIR, spec["csv"])

    _, old_rows = _read_existing(path)
    # Compare on the layer's natural key: whole-row comparison counts the same
    # record at two coordinate precisions as two distinct ones.
    old_distinct = len({spec["key"](r) for r in old_rows}) if old_rows else 0

    print(f"current  : {len(old_rows):,} rows ({old_distinct:,} distinct) in {spec['csv']}")

    try:
        if spec.get("kind") == "datastore":
            payload = datagov.fetch_datastore(spec["resource_id"], spec["label"])
        else:
            payload = datagov.fetch_geojson(spec["resource_id"], spec["label"])
    except Exception as exc:
        print(f"  [!] fetch failed: {exc}")
        print(f"      {spec['csv']} left unchanged.")
        return 1

    # The schools builder needs the current rows to carry geocoded coordinates
    # across; the geometry layers do not.
    if spec.get("kind") == "datastore":
        rows, skipped = spec["build"](payload, old_rows)
    else:
        rows, skipped = spec["build"](payload)

    # Deduplicate on the layer's natural key, keeping first occurrence.
    seen, deduped = set(), []
    for row in rows:
        k = spec["key"](row)
        if k in seen:
            continue
        seen.add(k)
        deduped.append(row)

    dupes = len(rows) - len(deduped)
    print(f"fetched  : {len(rows):,} features -> {len(deduped):,} distinct"
          f"{f' ({dupes:,} duplicates dropped)' if dupes else ''}"
          f"{f', {skipped} skipped' if skipped else ''}")

    if old_distinct and len(deduped) < old_distinct * (1 - SHRINK_LIMIT):
        print(f"  [!] refusing: {len(deduped):,} is more than "
              f"{SHRINK_LIMIT:.0%} below the current {old_distinct:,} distinct rows.")
        if not force:
            print("      Pass --force if this shrink is expected.")
            return 1
        print("      --force given, continuing.")

    names = {r[spec["name_field"]] for r in deduped}
    print(f"         : {len(names):,} distinct {spec['name_field']} values")

    if not apply:
        print("  Dry run; pass --apply to write.")
        return 0

    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=spec["fields"],
                                quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(deduped)
    print(f"  wrote {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("layers", nargs="*", choices=list(LAYERS) + [],
                    help="layers to refresh (default: all)")
    ap.add_argument("--apply", action="store_true",
                    help="write the CSVs (default is a dry run)")
    ap.add_argument("--force", action="store_true",
                    help="allow a rebuild that shrinks the data sharply")
    args = ap.parse_args()

    layers = args.layers or list(LAYERS)
    failed = []
    for i, name in enumerate(layers):
        print(f"\n--- {name}: {LAYERS[name]['label']} ---")
        if refresh(name, args.apply, args.force) != 0:
            failed.append(name)
        if i < len(layers) - 1:
            time.sleep(datagov.BETWEEN_DATASETS_S)

    if failed:
        print(f"\nFailed: {', '.join(failed)}")
        return 1
    if args.apply:
        print("\nDone. Restart the agent to pick up the new data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
