#!/usr/bin/env python
"""
geocode_schools.py
------------------
Fill in the missing coordinates in db/init/data/sg_schools.csv.

MOE publishes no coordinates, so each school's `geom_4326` is resolved from
its `postal_code` via OneMap (db/onemap.py: 1.2 s between requests,
exponential backoff on 429, successes cached and failures left to retry).
A second run is instant because everything is cached.

Usage:
    python db/geocode_schools.py              # dry run: report what is missing
    python db/geocode_schools.py --apply      # geocode and write the CSV
    python db/geocode_schools.py --apply --limit 20   # try a small batch first
    python db/geocode_schools.py --apply --reverify   # re-check existing points

Written coordinates use the same `POINT (lon lat)` WKT form that sg_parks.csv
already uses, so agent/local_store.py reads them with no code change.

Each result is verified before it is written. A postal-code lookup returns the
first match for that code, which is not always the school -- some campuses
share a postal code with a neighbouring institution 100-160 m away. When the
building OneMap returns does not look like the school, the school NAME is
searched instead and used only if it resolves to the same postal code.

Attribution: results are from OneMap, (c) Singapore Land Authority.
"""

import argparse
import csv
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onemap  # noqa: E402
import _env  # noqa: F401,E402  (loads .env)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "init", "data")
SCHOOLS_CSV = os.path.join(DATA_DIR, "sg_schools.csv")
CACHE = os.path.join(DATA_DIR, ".onemap_school_cache.json")

# Singapore's bounds; a resolved point outside these is wrong, not merely odd.
SG_LAT = (1.15, 1.50)
SG_LON = (103.6, 104.1)


def _in_singapore(lat, lon) -> bool:
    return SG_LAT[0] <= lat <= SG_LAT[1] and SG_LON[0] <= lon <= SG_LON[1]


# Words too common to prove a building is the right school.
_GENERIC = {
    "SCHOOL", "PRIMARY", "SECONDARY", "JUNIOR", "COLLEGE", "INSTITUTION",
    "THE", "OF", "AND", "SG", "SINGAPORE", "CAMPUS",
}


def _normalise(text: str) -> str:
    """Upper-case, strip bracketed notes such as '(U/C)', and flatten spacing."""
    text = re.sub(r"\(.*?\)", " ", (text or "").upper())
    text = text.replace(".", "").replace("'", "").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def _looks_like(building: str, school_name: str) -> bool:
    """
    Whether OneMap's building plausibly names this school.

    Exact match, a shared distinctive word, or one name containing the other,
    since OneMap abbreviates. Generic words like "SCHOOL" are excluded from the
    word test: matching on those would accept any neighbouring building.
    """
    b, s = _normalise(building), _normalise(school_name)
    if not b:
        return False
    if b == s or b in s or s in b:
        return True
    return bool((set(b.split()) & set(s.split())) - _GENERIC)


def _resolve_school(row, cache):
    """
    Best OneMap record for one school, as (record, note).

    Tries the postal code first, falling back to the school name when the
    returned building does not look like the school, and accepts that only when
    it agrees on the postal code so a same-named school elsewhere cannot be
    substituted.
    """
    postal = (row.get("postal_code") or "").strip().zfill(6)
    name = (row.get("school_name") or "").strip()
    by_postal = cache.get(postal)

    if not by_postal:
        return None, None
    if _looks_like(by_postal.get("building", ""), name):
        return by_postal, None

    by_name = onemap.resolve_one(name, CACHE)
    if not by_name:
        return by_postal, f"unverified (OneMap returned {by_postal.get('building')!r})"
    if str(by_name.get("postal", "")).strip().zfill(6) != postal:
        # A different postal code means a different site; trust MOE's.
        return by_postal, (f"unverified (name search gave postal "
                           f"{by_name.get('postal')}, MOE says {postal})")
    return by_name, (f"corrected: postal gave {by_postal.get('building')!r}, "
                     f"name gave {by_name.get('building')!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=SCHOOLS_CSV, help="schools CSV to update")
    ap.add_argument("--apply", action="store_true",
                    help="write the CSV (default is a dry run)")
    ap.add_argument("--limit", type=int,
                    help="only resolve this many postal codes (for a trial run)")
    ap.add_argument("--reverify", action="store_true",
                    help="re-check schools that already have coordinates, and "
                         "correct any whose postal code resolved to a "
                         "neighbouring building")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        raise SystemExit(f"Not found: {args.csv}")

    with io.open(args.csv, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if "geom_4326" not in fieldnames or "postal_code" not in fieldnames:
        raise SystemExit("CSV needs both postal_code and geom_4326 columns.")

    missing = (rows if args.reverify
               else [r for r in rows if not (r.get("geom_4326") or "").strip()])
    postals = [
        (r.get("postal_code") or "").strip().zfill(6)
        for r in missing
        if (r.get("postal_code") or "").strip()
    ]
    no_postal = len(missing) - len(postals)

    print(f"schools        : {len(rows):,}")
    print(f"missing geom   : {len(missing):,}")
    print(f"  with postal  : {len(postals):,}")
    print(f"  no postal    : {no_postal:,}")

    if not postals:
        print("Nothing to geocode.")
        return 0

    todo = sorted(set(postals))
    if args.limit:
        todo = todo[:args.limit]

    if not args.apply:
        cached = onemap._load_cache(CACHE)
        fresh = [p for p in todo if p not in cached]
        mins = len(fresh) * onemap.ONEMAP_DELAY_S / 60
        print(f"\nWould resolve {len(fresh):,} uncached postal codes "
              f"(~{mins:.0f} min at {onemap.ONEMAP_DELAY_S}s/request).")
        print("Re-run with --apply to geocode and write the CSV.")
        return 0

    print()
    cache = onemap.resolve(todo, CACHE, label="school postal codes")

    updated = skipped = suspect = corrected = 0
    for row in rows:
        if not args.reverify and (row.get("geom_4326") or "").strip():
            continue
        rec, note = _resolve_school(row, cache)
        if not rec:
            skipped += 1
            continue
        if note:
            print(f"  {row.get('school_name')}: {note}")
            if note.startswith("corrected"):
                corrected += 1
        lat, lon = rec.get("lat"), rec.get("lon")
        if not (lat and lon):
            skipped += 1
            continue
        if not _in_singapore(lat, lon):
            # Better to leave it blank than to plant a school in the sea.
            print(f"  [!] {row.get('school_name') or row.get('postal_code')}: "
                  f"({lat}, {lon}) outside Singapore -- left blank")
            suspect += 1
            continue
        # Same WKT form sg_parks.csv uses: POINT (lon lat), lon first.
        wkt = f"POINT ({lon} {lat})"
        if wkt == (row.get("geom_4326") or "").strip():
            continue  # already correct; nothing to rewrite
        row["geom_4326"] = wkt
        updated += 1

    print(f"\nresolved       : {updated:,}")
    if corrected:
        print(f"  of which      : {corrected:,} corrected by name search")
    print(f"still missing  : {skipped:,}")
    if suspect:
        print(f"out of bounds  : {suspect:,}")

    if not updated:
        print("No rows changed; CSV left alone.")
        return 0

    with io.open(args.csv, "w", encoding="utf-8", newline="") as fh:
        # QUOTE_MINIMAL matches how the file is already written, so the diff
        # shows the geom_4326 column changing rather than every field regaining
        # quotes it never had.
        writer = csv.DictWriter(fh, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {args.csv}")
    print("Restart the agent to pick up the new coordinates.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
