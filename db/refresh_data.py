#!/usr/bin/env python
"""
refresh_data.py
---------------
One entry point for keeping db/init/data/ current.

The agent reads those CSVs directly, so refreshing data is a file write plus a
restart -- there is no database to migrate and no container to rebuild.

Stages:

  resale   Top up the resale transactions from data.gov.sg dataset
           d_8b84c4ee58e3cfc0ece0d773c8ca6abc, via the sibling repo's fetched
           CSV. Adds only months newer than what is already present, written to
           a per-year file so each refresh is a reviewable diff.

  geodata  Rebuild mrt_exits.csv, sg_parks.csv and sg_schools.csv from their
           data.gov.sg datasets. These are small and fully published, so they
           are replaced rather than topped up; a rebuild that would shrink a
           layer sharply is refused unless forced.

  schools  Geocode any school missing coordinates through OneMap.

Order matters: MOE publishes no coordinates, so `geodata` carries existing ones
across by postal code and leaves relocated or newly added schools blank, which
`schools` then fills. Running with no stage argument does both in that order.

Every stage is dry-run by default and idempotent: re-running when nothing is
stale does nothing. OneMap lookups are cached, so a second run costs no
requests, and an interrupted run resumes where it stopped.

Usage:
    python db/refresh_data.py                   # report what is stale
    python db/refresh_data.py --apply           # refresh everything
    python db/refresh_data.py --apply geodata   # just one stage

To pull genuinely new months first, run the sibling fetcher:
    python ../hdb-price-predictor/pipeline_public/01_fetch_data.py
"""

import argparse
import os
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

STAGES = {
    "resale": ("refresh_resale_data.py", "resale transactions (data.gov.sg)"),
    "geodata": ("refresh_geodata.py", "MRT exits + parks + schools (data.gov.sg)"),
    "schools": ("geocode_schools.py", "school coordinates (OneMap)"),
}


def run_stage(name: str, apply: bool) -> int:
    script, description = STAGES[name]
    # Flush before handing the terminal to the child, or the header
    # appears after the child's output.
    print(f"\n{'=' * 70}")
    print(f"  {name}: {description}")
    print(f"{'=' * 70}", flush=True)

    cmd = [sys.executable, os.path.join(_THIS_DIR, script)]
    if apply:
        cmd.append("--apply")
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Refresh the seed data the agent reads.")
    ap.add_argument("stages", nargs="*", choices=list(STAGES) + [],
                    help="stages to run (default: all)")
    ap.add_argument("--apply", action="store_true",
                    help="write changes (default is a dry run)")
    args = ap.parse_args()

    stages = args.stages or list(STAGES)

    failed = []
    for name in stages:
        if run_stage(name, args.apply) != 0:
            failed.append(name)

    print(f"\n{'=' * 70}")
    if failed:
        print(f"  FAILED: {', '.join(failed)}")
        return 1
    if args.apply:
        print("  Done. Restart the agent to pick up the new data.")
    else:
        print("  Dry run. Re-run with --apply to write changes.")
    print(f"{'=' * 70}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
