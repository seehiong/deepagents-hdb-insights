#!/usr/bin/env python
"""
refresh_resale_data.py
----------------------
Top up db/init/data/ with resale transactions newer than what is already there.

The agent reads these CSVs directly (see agent/local_store.py), so refreshing
the data is a file write plus a restart -- there is no database to migrate and
no container to rebuild.

Source (in order of preference):
  1. --csv PATH
  2. HDB_RESALE_CSV environment variable
  3. the sibling repo's fetched copy:
     ../hdb-price-predictor/pipeline_public/data/resale_flat_prices_2017_present.csv

That CSV is produced by hdb-price-predictor/pipeline_public/01_fetch_data.py,
which pages data.gov.sg dataset d_8b84c4ee58e3cfc0ece0d773c8ca6abc (HDB Resale
Flat Prices). Run that script first to pull genuinely new months.

New rows are written to a per-year file (resale_flat_price_<YEAR>.csv) so each
refresh is an additive, reviewable diff rather than a rewrite of a large
existing file. local_store.py picks up any resale_flat_price_*.csv it finds.

Usage:
    python db/refresh_resale_data.py            # dry run, reports the gap
    python db/refresh_resale_data.py --apply    # write the new rows
"""

import argparse
import csv
import glob
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401,E402  (loads .env)

COLUMNS = [
    "month", "town", "flat_type", "block", "street_name",
    "storey_range", "floor_area_sqm", "flat_model",
    "lease_commence_date", "remaining_lease", "resale_price",
]

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
DATA_DIR = os.path.join(_THIS_DIR, "init", "data")
_SIBLING_CSV = os.path.normpath(os.path.join(
    _REPO_ROOT, "..", "hdb-price-predictor",
    "pipeline_public", "data", "resale_flat_prices_2017_present.csv",
))


def resolve_csv(explicit):
    for candidate in (explicit, os.environ.get("HDB_RESALE_CSV"), _SIBLING_CSV):
        if candidate and os.path.isfile(candidate):
            return candidate
    raise SystemExit(
        "Could not find the resale CSV. Pass --csv PATH, set HDB_RESALE_CSV, "
        f"or fetch it into {_SIBLING_CSV}"
    )


def current_max_month(data_dir: str):
    """Latest `month` across every resale CSV already in the data directory."""
    newest = None
    for path in sorted(glob.glob(os.path.join(data_dir, "resale_flat_price_*.csv"))):
        with io.open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                m = (row.get("month") or "").strip()
                if m and (newest is None or m > newest):
                    newest = m
    return newest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="source resale CSV")
    ap.add_argument("--data-dir", default=DATA_DIR, help="seed data directory")
    ap.add_argument("--apply", action="store_true",
                    help="write the new rows (default is a dry run)")
    args = ap.parse_args()

    path = resolve_csv(args.csv)
    print(f"source CSV : {path}")
    print(f"data dir   : {args.data_dir}")

    max_month = current_max_month(args.data_dir)
    if max_month is None:
        print("No existing resale CSVs found -- nothing to compare against.")
        return 1
    print(f"current    : latest month {max_month}")

    with io.open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"CSV is missing expected columns: {missing}")
        new_rows = [r for r in reader if (r.get("month") or "") > max_month]

    if not new_rows:
        print("Already up to date -- nothing to write.")
        return 0

    months = sorted({r["month"] for r in new_rows})
    print(f"new rows   : {len(new_rows):,} spanning {months[0]} .. {months[-1]}")

    by_year = {}
    for r in new_rows:
        by_year.setdefault(r["month"][:4], []).append(r)

    if not args.apply:
        for year, rows in sorted(by_year.items()):
            target = os.path.join(args.data_dir, f"resale_flat_price_{year}.csv")
            verb = "append to" if os.path.isfile(target) else "create"
            print(f"  would {verb} {os.path.basename(target)} (+{len(rows):,} rows)")
        print("\nDry run. Re-run with --apply to write.")
        return 0

    for year, rows in sorted(by_year.items()):
        target = os.path.join(args.data_dir, f"resale_flat_price_{year}.csv")
        exists = os.path.isfile(target)
        mode = "a" if exists else "w"
        with io.open(target, mode, encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            if not exists:
                w.writeheader()
            w.writerows(rows)
        print(f"  {'appended' if exists else 'created'} "
              f"{os.path.basename(target)} (+{len(rows):,} rows)")

    print(f"\ndone. Restart the agent to pick up the new data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
