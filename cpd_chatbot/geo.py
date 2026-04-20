"""Geocode street addresses (Chicago area) using OpenStreetMap Nominatim."""

from __future__ import annotations

from typing import Any

from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError


def geocode_address(address: str, *, timeout: int = 12) -> dict[str, Any]:
    """
    Return latitude/longitude for a free-text address.
    Appends Chicago, IL context when the string looks like a street address.
    """
    q = (address or "").strip()
    if not q:
        return {"ok": False, "error": "Empty address."}

    if not any(x in q.lower() for x in ("chicago", "il", "illinois", "usa", "united states")):
        q = f"{q}, Chicago, IL, USA"

    geolocator = Nominatim(user_agent="cpd_facilities_chatbot_te440", timeout=timeout)
    try:
        loc = geolocator.geocode(q, timeout=timeout)
    except (GeocoderTimedOut, GeocoderServiceError) as e:
        return {"ok": False, "error": f"Geocoding service error: {e}"}

    if loc is None:
        return {"ok": False, "error": "Could not find that address. Try adding a ZIP code or “Chicago, IL.”"}

    return {
        "ok": True,
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
        "display_name": loc.address or q,
    }
