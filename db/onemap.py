"""
onemap.py
---------
Shared OneMap geocoding client.

Matches the pacing in hdb-price-predictor/pipeline_public/02c_enrich_property_info.py:

  * 1.2 s between requests.
  * Exponential backoff on HTTP 429 (1.2 s * 2^attempt, up to 3 attempts),
    then give up on that value rather than hammering the service.
  * Successful lookups are cached; failures are NOT, so an interrupted or
    rate-limited run resumes by running again and retries only what is missing.
  * The cache is checkpointed every 250 lookups.

No API key, token or account is needed. OneMap gates some endpoints behind a
Bearer token (/public/revgeocode returns 401 without one), but
/common/elastic/search is public. Nothing here reads credentials.

API terms require attribution to OneMap and the Singapore Land Authority; see
the data attribution section of README.md.
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

ONEMAP_SEARCH = ("https://www.onemap.gov.sg/api/common/elastic/search"
                 "?searchVal={}&returnGeom=Y&getAddrDetails=Y&pageNum=1")

# Raising this is the wrong way to make a run faster; the cache is.
ONEMAP_DELAY_S = 1.2
ONEMAP_MAX_RETRIES = 3
CHECKPOINT_EVERY = 250

USER_AGENT = "autonomous-hdb-deepagents/1.0"


def _load_cache(path: str) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(path: str, cache: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=0, sort_keys=True)


def _fetch(search_value: str):
    """
    One OneMap lookup, with 429 backoff.

    Returns a record dict on success, {} when OneMap has no match (a real
    answer worth caching), or None when the lookup did not complete (worth
    retrying on a later run, so the caller must not cache it).
    """
    for attempt in range(ONEMAP_MAX_RETRIES):
        try:
            req = urllib.request.Request(
                ONEMAP_SEARCH.format(urllib.parse.quote(str(search_value))),
                headers={"User-Agent": USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                results = json.loads(resp.read().decode("utf-8")).get("results") or []
            if not results:
                return {}
            top = results[0]
            lat = float(top.get("LATITUDE", 0) or 0)
            lon = float(top.get("LONGITUDE", 0) or 0)
            if not (lat and lon):
                return {}
            return {
                "building": str(top.get("BUILDING", "")).strip().upper(),
                "blk": str(top.get("BLK_NO", "")).strip().upper(),
                "street": str(top.get("ROAD_NAME", "")).strip().upper(),
                "postal": str(top.get("POSTAL", "")).strip(),
                "lat": lat,
                "lon": lon,
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(ONEMAP_DELAY_S * (2 ** attempt))
                continue
            return None
        except Exception:
            return None
    return None


def resolve(search_values, cache_path: str, label: str = "values") -> dict:
    """
    Resolve an iterable of search values (postal codes, addresses) to OneMap
    records, using `cache_path` as a resumable cache.

    Returns {search_value: record}, where a record may be {} for "OneMap has no
    match". Values that could not be reached are absent, so a later run retries
    them.
    """
    cache = _load_cache(cache_path)
    wanted = [str(v).strip() for v in search_values if str(v).strip()]
    todo = sorted({v for v in wanted if v not in cache})

    if not todo:
        print(f"  OneMap: all {len(set(wanted)):,} {label} already cached.")
        return cache

    minutes = len(todo) * ONEMAP_DELAY_S / 60
    print(f"  OneMap: resolving {len(todo):,} {label} "
          f"(~{minutes:.0f} min at {ONEMAP_DELAY_S}s/request, cached for next time)")

    failures = 0
    for i, value in enumerate(todo, 1):
        record = _fetch(value)
        if record is None:
            failures += 1
        else:
            cache[value] = record

        if i % CHECKPOINT_EVERY == 0 or i == len(todo):
            print(f"    {i:,}/{len(todo):,} ({failures} unresolved)")
            _save_cache(cache_path, cache)

        time.sleep(ONEMAP_DELAY_S)

    _save_cache(cache_path, cache)
    if failures:
        print(f"  [!] {failures} lookups did not complete; run again to retry them.")
    return cache


def resolve_one(search_value: str, cache_path: str):
    """
    Resolve a single value, using and updating the cache.

    Same caching rule as `resolve`: a completed lookup is stored (including a
    "no match" {}), a failed one is not, so it retries next run.
    """
    cache = _load_cache(cache_path)
    key = str(search_value).strip()
    if key in cache:
        return cache[key]
    record = _fetch(key)
    if record is None:
        return None
    cache[key] = record
    _save_cache(cache_path, cache)
    time.sleep(ONEMAP_DELAY_S)
    return record
