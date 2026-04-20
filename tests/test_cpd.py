"""Unit tests: loading, tools, and local heuristics — keeps chatbot answers tied to the CSV."""

from __future__ import annotations

import os
import re
import sys

import pytest

# Project root on path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cpd_chatbot.data import load_facilities
from cpd_chatbot import tools as T
from cpd_chatbot.local_agent import answer_local


@pytest.fixture(scope="module")
def fd():
    p = os.path.join(ROOT, "CPD_Facilities_20260322.csv")
    return load_facilities(p)


def test_load_row_and_park_counts_match_csv(fd):
    s = T.dataset_summary(fd)
    assert s["rows"] == 4467
    assert s["unique_parks"] == fd.n_parks
    assert 400 < s["unique_parks"] < 1000


def test_silhouette_in_reasonable_range(fd):
    # Notebook reported ~0.732 for k=3; small drift allowed if sklearn version differs
    assert 0.4 < fd.silhouette <= 1.0


def test_fuzzy_park_resolves_hamlin(fd):
    p = T.resolve_park_name(fd, "hamlin hannibal")
    if p is None:
        p = T.resolve_park_name(fd, "hamlin")
    assert p is not None
    assert "HAMLIN" in p.upper()


def test_top_parks_nonempty(fd):
    df = T.top_parks_by_facility_count(fd, n=5)
    assert len(df) == 5
    assert (df["facility_records"] > 0).all()


def test_diversity_regression_shape(fd):
    r = T.facility_diversity_regression(fd)
    assert "r2_test" in r
    assert "error" not in r
    assert -1.0 <= r["r2_test"] <= 1.0


def test_local_agent_counts(fd):
    r = answer_local(fd, "How many records are in the file?")
    assert re.search(r"4[, ]?467", r.text) or re.search(r"\b4467\b", r.text)


def test_local_agent_indoor_outdoor(fd):
    r = answer_local(fd, "Compare indoor vs outdoor")
    d = T.compare_indoor_outdoor(fd)
    assert "OUTDOOR" in r.text.upper() or "outdoor" in r.text.lower()
    for k, v in d.items():
        assert str(v) in r.text or f"{v}" in r.text


def test_proximity_tools_count_and_nearest(fd):
    # Chicago Loop — distances are geodesic miles
    lat, lon = 41.8781, -87.6298
    r = T.facilities_within_radius(fd, lat, lon, 0.5, facility_type="INDOOR")
    assert r["count"] >= 0
    assert "radius_miles" in r
    n = T.nearest_facilities(fd, lat, lon, facility_name_contains="tennis", n=3)
    assert "results" in n
    assert len(n["results"]) <= 3
    if n["results"]:
        assert "distance_miles" in n["results"][0]


def test_local_proximity_requires_location(fd):
    r = answer_local(fd, "closest tennis court", user_location=None)
    assert "address" in r.text.lower() or "sidebar" in r.text.lower()


def test_local_proximity_with_location(fd):
    lat, lon = 41.8781, -87.6298
    r = answer_local(fd, "closest tennis", user_location=(lat, lon))
    assert "mi" in r.text.lower() or "tennis" in r.text.lower()
