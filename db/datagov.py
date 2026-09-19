"""
datagov.py
----------
Shared client for data.gov.sg, covering both shapes it serves:

  * file datasets (GeoJSON, KML) via the poll-download endpoint
  * datastore tables (CSV-like records) via the paged datastore_search API

Which endpoint a dataset uses is a property of the dataset, not a choice:
tables (MOE schools) answer on datastore_search, while layers (LTA MRT exits,
NParks parks) are file downloads reached through poll-download, which hands
back a signed S3 URL.

  * Both fetchers parse and validate before returning, so a truncated or error
    response never replaces a good local copy. `fetch_datastore` also checks
    the row count against the total the API reports.
  * `feature_attributes` handles both attribute encodings: older KML
    conversions bury fields in an HTML table inside `Description`, current
    GeoJSON exports expose them as plain properties. Reading only one form
    fails silently against the other -- it matches nothing and writes an empty
    file while reporting success.
  * Exponential backoff on HTTP 429; both endpoints rate limit.

Attribution: datasets are provided under the Singapore Open Data Licence; see
the attribution section of README.md.
"""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

POLL_DOWNLOAD_URL = ("https://api-open.data.gov.sg/v1/public/api/datasets/"
                     "{}/poll-download")
DATASTORE_URL = "https://data.gov.sg/api/action/datastore_search"

DATASTORE_BATCH = 5000

USER_AGENT = "autonomous-hdb-deepagents/1.0"
HEADERS = {"User-Agent": USER_AGENT}

MAX_RETRIES = 4
BACKOFF_BASE_S = 3.0

# Courtesy pause so a multi-dataset refresh does not arrive as a burst.
BETWEEN_DATASETS_S = 2.0


def _get(url: str, timeout: int = 300) -> bytes:
    """GET with exponential backoff on HTTP 429."""
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < MAX_RETRIES - 1:
                wait = BACKOFF_BASE_S * (2 ** attempt)
                print(f"    rate limited, retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"gave up after {MAX_RETRIES} attempts: {url}")


def fetch_geojson(resource_id: str, label: str = "dataset") -> dict:
    """
    Download and parse a data.gov.sg file dataset.

    Returns the parsed GeoJSON. Raises rather than returning partial data, so
    the caller never writes a half-downloaded layer over a good one.
    """
    print(f"  Resolving download URL for {label}...")
    payload = json.loads(_get(POLL_DOWNLOAD_URL.format(resource_id), 60).decode("utf-8"))
    url = (payload.get("data") or {}).get("url")
    if not url:
        raise RuntimeError(payload.get("errMsg") or "no download URL returned")

    print(f"  Downloading {label}...")
    raw = _get(url)
    data = json.loads(raw)  # validate before the caller writes anything

    features = data.get("features") or []
    print(f"  Received {len(features):,} features ({len(raw) / 1024:.0f} KB)")
    if not features:
        raise RuntimeError(f"{label} returned no features")
    return data


def feature_attributes(feature: dict) -> dict:
    """
    A feature's attributes regardless of how the export encodes them: an HTML
    table inside `Description` (older KML conversions) or plain properties.
    """
    props = feature.get("properties", {}) or {}
    description = props.get("Description", "")
    if description:
        parsed = dict(re.findall(r"<th>(.*?)</th>\s*<td>(.*?)</td>", description))
        if parsed:
            return parsed
    return {k: ("" if v is None else str(v)) for k, v in props.items()}


def feature_point(geometry: dict):
    """
    A representative (lon, lat) for a geometry.

    Polygons give the average vertex of the outer ring rather than a true
    centroid: metres of difference for these footprints, and no shapely.
    """
    if not geometry:
        return None
    gtype = geometry.get("type")
    if gtype == "Point":
        c = geometry.get("coordinates") or []
        return (float(c[0]), float(c[1])) if len(c) >= 2 else None
    if gtype == "Polygon":
        ring = (geometry.get("coordinates") or [[]])[0]
    elif gtype == "MultiPolygon":
        coords = geometry.get("coordinates") or [[[]]]
        ring = coords[0][0]
    else:
        return None
    if not ring:
        return None
    return (sum(p[0] for p in ring) / len(ring),
            sum(p[1] for p in ring) / len(ring))


def fetch_datastore(resource_id: str, label: str = "table",
                    batch_size: int = DATASTORE_BATCH) -> list:
    """
    Download every record of a data.gov.sg datastore table.

    Pages with `sort=_id asc`, since an unsorted page boundary can repeat or
    skip rows as the server reorders. Raises rather than returning a partial
    table.
    """
    records = []
    offset = 0
    total = None

    while True:
        params = urllib.parse.urlencode({
            "resource_id": resource_id,
            "limit": batch_size,
            "offset": offset,
            "sort": "_id asc",
        })
        payload = json.loads(_get(f"{DATASTORE_URL}?{params}", 60).decode("utf-8"))
        if not payload.get("success"):
            raise RuntimeError(f"{label}: datastore reported success=False")

        result = payload.get("result") or {}
        batch = result.get("records") or []
        if total is None:
            total = result.get("total")
            print(f"  {label}: {total:,} records to fetch")

        records.extend(batch)
        if len(batch) < batch_size or (total and len(records) >= total):
            break
        offset += batch_size

    if total is not None and len(records) != total:
        raise RuntimeError(
            f"{label}: fetched {len(records):,} records but the API reported "
            f"{total:,}; refusing to write a partial table."
        )

    print(f"  Received {len(records):,} records")
    if not records:
        raise RuntimeError(f"{label} returned no records")
    return records
