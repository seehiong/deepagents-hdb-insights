"""
Tests for the school geocoding verification.

A postal-code lookup returns the first match for that code, which is not always
the school. Two real cases in the MOE data:

    487012  ->  ALL SAINTS' CHURCH        (not ANGLICAN HIGH SCHOOL)    108 m off
    678117  ->  BOYS' TOWN SINGAPORE      (not ASSUMPTION ENGLISH)      164 m off

These pin the check that catches that, and the guard that stops the fallback
from substituting a same-named school at a different site.
"""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "db"))

import geocode_schools as gs  # noqa: E402


# ---------------------------------------------------------------------------
# Name matching
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("building,school", [
    ("ANGLICAN HIGH SCHOOL", "ANGLICAN HIGH SCHOOL"),
    ("HAI SING CATHOLIC SCHOOL (U/C)", "HAI SING CATHOLIC SCHOOL"),   # under construction
    ("SCHOOL OF THE ARTS (SOTA)", "SCHOOL OF THE ARTS, SINGAPORE"),   # abbreviated
    ("ST ANDREWS JUNIOR COLLEGE", "ST. ANDREW'S JUNIOR COLLEGE"),     # punctuation
])
def test_matching_buildings_are_accepted(building, school):
    assert gs._looks_like(building, school)


@pytest.mark.parametrize("building,school", [
    ("ALL SAINTS' CHURCH, SINGAPORE", "ANGLICAN HIGH SCHOOL"),
    ("BOYS' TOWN SINGAPORE", "ASSUMPTION ENGLISH SCHOOL"),
    ("", "ANGLICAN HIGH SCHOOL"),
])
def test_wrong_buildings_are_rejected(building, school):
    assert not gs._looks_like(building, school)


def test_generic_words_alone_do_not_verify():
    """
    Sharing only "SCHOOL" must not count -- otherwise any neighbouring school
    would verify any other, which is exactly the failure being guarded against.
    """
    assert not gs._looks_like("SOME OTHER SCHOOL", "ANGLICAN HIGH SCHOOL")
    assert not gs._looks_like("A PRIMARY SCHOOL", "B PRIMARY SCHOOL")


# ---------------------------------------------------------------------------
# Resolution, without touching the network
# ---------------------------------------------------------------------------
def _row(name, postal):
    return {"school_name": name, "postal_code": postal}


def test_matching_postal_result_is_used_directly(monkeypatch):
    def fail(*_a, **_k):
        raise AssertionError("must not call OneMap when the postal result matches")
    monkeypatch.setattr(gs.onemap, "resolve_one", fail)

    cache = {"519421": {"building": "HAI SING CATHOLIC SCHOOL (U/C)",
                        "lat": 1.3743, "lon": 103.9545, "postal": "519421"}}
    rec, note = gs._resolve_school(_row("HAI SING CATHOLIC SCHOOL", "519421"), cache)
    assert rec is not None
    assert rec["lat"] == 1.3743
    assert note is None


def test_mismatched_building_is_corrected_by_name(monkeypatch):
    monkeypatch.setattr(gs.onemap, "resolve_one", lambda *_a, **_k: {
        "building": "ANGLICAN HIGH SCHOOL",
        "lat": 1.331181, "lon": 103.941853, "postal": "487012",
    })
    cache = {"487012": {"building": "ALL SAINTS' CHURCH, SINGAPORE",
                        "lat": 1.330581, "lon": 103.941083, "postal": "487012"}}
    rec, note = gs._resolve_school(_row("ANGLICAN HIGH SCHOOL", "487012"), cache)
    assert rec is not None and note is not None
    assert rec["building"] == "ANGLICAN HIGH SCHOOL"
    assert note.startswith("corrected")


def test_name_result_at_a_different_postal_is_refused(monkeypatch):
    """
    The fallback must not substitute a same-named school elsewhere. MOE's
    postal code is authoritative for which site is meant.
    """
    monkeypatch.setattr(gs.onemap, "resolve_one", lambda *_a, **_k: {
        "building": "EXAMPLE SCHOOL", "lat": 1.40, "lon": 103.80,
        "postal": "999999",
    })
    cache = {"487012": {"building": "SOME OTHER PLACE",
                        "lat": 1.33, "lon": 103.94, "postal": "487012"}}
    rec, note = gs._resolve_school(_row("EXAMPLE SCHOOL", "487012"), cache)
    assert rec is not None and note is not None
    assert rec["building"] == "SOME OTHER PLACE"   # kept MOE's postal result
    assert "unverified" in note


def test_unreachable_name_lookup_keeps_the_postal_result(monkeypatch):
    monkeypatch.setattr(gs.onemap, "resolve_one", lambda *_a, **_k: None)
    cache = {"487012": {"building": "SOME OTHER PLACE",
                        "lat": 1.33, "lon": 103.94, "postal": "487012"}}
    rec, note = gs._resolve_school(_row("EXAMPLE SCHOOL", "487012"), cache)
    assert rec is not None and note is not None
    assert rec["building"] == "SOME OTHER PLACE"
    assert "unverified" in note


def test_missing_postal_record_resolves_to_nothing():
    rec, note = gs._resolve_school(_row("EXAMPLE SCHOOL", "487012"), {})
    assert rec is None


# ---------------------------------------------------------------------------
# The two corrections, as they now stand in the data
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("school,lat,lon", [
    ("ANGLICAN HIGH SCHOOL", 1.331181, 103.941853),
    ("ASSUMPTION ENGLISH SCHOOL", 1.368382, 103.766688),
])
def test_corrected_schools_kept_their_corrected_positions(school, lat, lon):
    """
    Guards against a later refresh quietly reverting these to the neighbouring
    building the postal code resolves to.
    """
    import csv
    import io

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "db", "init", "data", "sg_schools.csv")
    with io.open(path, encoding="utf-8", newline="") as fh:
        row = next(r for r in csv.DictReader(fh) if r["school_name"] == school)

    # Compare numerically within ~10 m, not as strings: the file stores full
    # precision, and what matters is that the point is the school rather than
    # the neighbouring building ~100 m away.
    nums = re.findall(r"-?\d+\.\d+", row["geom_4326"])
    assert len(nums) == 2, row["geom_4326"]
    got_lon, got_lat = float(nums[0]), float(nums[1])
    assert got_lat == pytest.approx(lat, abs=1e-4)
    assert got_lon == pytest.approx(lon, abs=1e-4)
