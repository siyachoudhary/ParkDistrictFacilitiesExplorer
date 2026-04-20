"""Analytics primitives — single source of truth for chat answers and LLM tools."""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd
from geopy.distance import geodesic
from rapidfuzz import fuzz, process

from cpd_chatbot.data import FacilityData


def _rows_with_coords(fd: FacilityData) -> pd.DataFrame:
    df = fd.raw.copy()
    df["_lon"] = pd.to_numeric(df["x_coord"], errors="coerce")
    df["_lat"] = pd.to_numeric(df["y_coord"], errors="coerce")
    return df.dropna(subset=["_lon", "_lat"])


def _distance_miles(lat1: float, lon1: float, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Vectorized approximate miles using geodesic per row (dataset size ~5k is fine)."""
    user = (lat1, lon1)
    return pd.Series(
        [geodesic(user, (la, lo)).miles for la, lo in zip(lat2, lon2)],
        index=lat2.index,
    )


def nearest_facilities(
    fd: FacilityData,
    lat: float,
    lon: float,
    *,
    facility_name_contains: Optional[str] = None,
    facility_type: Optional[str] = None,
    n: int = 8,
) -> dict[str, Any]:
    """Closest facility rows to a point (WGS84 lat, lon)."""
    n = max(1, min(30, int(n)))
    df = _rows_with_coords(fd)
    if facility_type:
        ft = facility_type.upper().strip()
        df = df[df["facility_t"].fillna("").str.upper() == ft]
    if facility_name_contains:
        q = facility_name_contains.lower().strip()
        df = df[df["facility_n"].fillna("").str.lower().str.contains(re.escape(q), regex=True)]
    if df.empty:
        return {"error": "No facilities match those filters with valid coordinates.", "results": []}

    dist = _distance_miles(lat, lon, df["_lat"], df["_lon"])
    df = df.assign(distance_miles=dist).sort_values("distance_miles").head(n)
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "park": r.get("park"),
                "facility_n": r.get("facility_n"),
                "facility_t": r.get("facility_t"),
                "distance_miles": round(float(r["distance_miles"]), 3),
                "lat": float(r["_lat"]),
                "lon": float(r["_lon"]),
            }
        )
    return {"results": rows, "n": len(rows)}


def facilities_within_radius(
    fd: FacilityData,
    lat: float,
    lon: float,
    radius_miles: float,
    *,
    facility_type: Optional[str] = None,
    facility_name_contains: Optional[str] = None,
    sample_limit: int = 40,
) -> dict[str, Any]:
    """Count (and sample) facilities within a great-circle distance in miles."""
    radius_miles = float(radius_miles)
    if radius_miles <= 0 or radius_miles > 50:
        return {"error": "Radius must be between 0 and 50 miles.", "count": 0}

    df = _rows_with_coords(fd)
    if facility_type:
        ft = facility_type.upper().strip()
        df = df[df["facility_t"].fillna("").str.upper() == ft]
    if facility_name_contains:
        q = facility_name_contains.lower().strip()
        df = df[df["facility_n"].fillna("").str.lower().str.contains(re.escape(q), regex=True)]

    if df.empty:
        return {"count": 0, "radius_miles": radius_miles, "sample": [], "note": "No matching rows with coordinates."}

    dist = _distance_miles(lat, lon, df["_lat"], df["_lon"])
    df = df.assign(distance_miles=dist)
    inside = df[df["distance_miles"] <= radius_miles].sort_values("distance_miles")
    sample = []
    sub = inside.head(sample_limit)
    for _, row in sub.iterrows():
        sample.append(
            {
                "park": row.get("park"),
                "facility_n": row.get("facility_n"),
                "facility_t": row.get("facility_t"),
                "distance_miles": round(float(row["distance_miles"]), 3),
                "lat": float(row["_lat"]),
                "lon": float(row["_lon"]),
            }
        )
    return {
        "count": int(len(inside)),
        "radius_miles": radius_miles,
        "sample": sample,
        "sample_truncated": len(inside) > sample_limit,
    }


def dataset_summary(fd: FacilityData) -> dict[str, Any]:
    missing_fn = int(fd.raw["facility_n"].isna().sum()) if "facility_n" in fd.raw.columns else 0
    missing_ft = int(fd.raw["facility_t"].isna().sum()) if "facility_t" in fd.raw.columns else 0
    return {
        "rows": fd.n_rows,
        "unique_parks": fd.n_parks,
        "missing_facility_name": missing_fn,
        "missing_facility_type": missing_ft,
        "facility_types": sorted(fd.raw["facility_t"].dropna().unique().tolist()),
        "source_file": fd.source_path,
        "kmeans_k": fd.k_clusters,
        "silhouette_score": round(fd.silhouette, 4),
    }


def count_facilities(
    fd: FacilityData,
    *,
    facility_type: Optional[str] = None,
    facility_name_contains: Optional[str] = None,
    park_name_contains: Optional[str] = None,
) -> dict[str, Any]:
    df = fd.raw.copy()
    if facility_type:
        ft = facility_type.upper().strip()
        df = df[df["facility_t"].str.upper() == ft]
    if facility_name_contains:
        q = facility_name_contains.lower()
        df = df[df["facility_n"].fillna("").str.lower().str.contains(re.escape(q), regex=True)]
    if park_name_contains:
        q = park_name_contains.lower()
        df = df[df["park"].fillna("").str.lower().str.contains(re.escape(q), regex=True)]
    return {"count": len(df), "filters": {"facility_type": facility_type, "facility_name_contains": facility_name_contains, "park_name_contains": park_name_contains}}


def facility_type_breakdown(fd: FacilityData) -> pd.DataFrame:
    vc = fd.raw["facility_t"].value_counts(dropna=False).rename_axis("facility_t").reset_index(name="count")
    return vc


def top_parks_by_facility_count(fd: FacilityData, n: int = 10) -> pd.DataFrame:
    n = max(1, min(50, int(n)))
    s = (
        fd.raw.groupby("park")
        .size()
        .sort_values(ascending=False)
        .head(n)
        .reset_index(name="facility_records")
    )
    return s


def list_facilities_at_park(fd: FacilityData, park_query: str, limit: int = 200) -> dict[str, Any]:
    match = resolve_park_name(fd, park_query)
    if not match:
        return {"error": f"No park matched for “{park_query}”.", "candidates": suggest_parks(fd, park_query, 5)}
    park = match
    sub = fd.raw[fd.raw["park"] == park]
    return {
        "park": park,
        "n_records": len(sub),
        "facilities": sub[["facility_n", "facility_t", "x_coord", "y_coord"]]
        .head(limit)
        .to_dict(orient="records"),
    }


def search_facilities(
    fd: FacilityData,
    query: str,
    *,
    in_park: Optional[str] = None,
    limit: int = 30,
) -> pd.DataFrame:
    q = query.lower().strip()
    df = fd.raw.copy()
    if in_park:
        pm = resolve_park_name(fd, in_park)
        if pm:
            df = df[df["park"] == pm]
    mask = (
        df["facility_n"].fillna("").str.lower().str.contains(re.escape(q), regex=True)
        | df["park"].fillna("").str.lower().str.contains(re.escape(q), regex=True)
    )
    out = df.loc[mask, ["park", "facility_n", "facility_t", "x_coord", "y_coord"]].head(limit)
    return out


def cluster_overview(fd: FacilityData) -> dict[str, Any]:
    ps = fd.park_summary.copy()
    means = ps.groupby("cluster")[["total_facilities", "unique_types"]].mean().round(2)
    by_c: dict[int, list[str]] = {}
    for c in sorted(ps["cluster"].unique()):
        by_c[int(c)] = sorted(ps.loc[ps["cluster"] == c, "park"].tolist())
    return {
        "k": fd.k_clusters,
        "silhouette": round(fd.silhouette, 4),
        "cluster_means": means.to_dict(),
        "parks_per_cluster": {str(k): len(v) for k, v in by_c.items()},
        "example_parks": {str(k): v[:8] for k, v in by_c.items()},
    }


def park_cluster(fd: FacilityData, park_query: str) -> dict[str, Any]:
    match = resolve_park_name(fd, park_query)
    if not match:
        return {"error": f"No park matched for “{park_query}”.", "candidates": suggest_parks(fd, park_query, 5)}
    row = fd.park_summary[fd.park_summary["park"] == match]
    if row.empty:
        return {"error": "Park not in summary table."}
    r = row.iloc[0]
    return {
        "park": match,
        "cluster": int(r["cluster"]),
        "total_facilities": int(r["total_facilities"]),
        "unique_types": int(r["unique_types"]),
    }


def unique_facility_names(fd: FacilityData, top_n: Optional[int] = None) -> list[str]:
    names = sorted(fd.raw["facility_n"].dropna().unique().tolist())
    if top_n is not None:
        return names[: top_n]
    return names


def _all_park_names(fd: FacilityData) -> list[str]:
    return sorted(fd.raw["park"].dropna().unique().tolist())


def resolve_park_name(fd: FacilityData, query: str, score_cutoff: int = 80) -> Optional[str]:
    q = query.strip()
    if not q:
        return None
    parks = _all_park_names(fd)
    direct = [p for p in parks if q.lower() in p.lower() or p.lower() in q.lower()]
    if len(direct) == 1:
        return direct[0]
    if q.upper() in {p.upper() for p in parks}:
        for p in parks:
            if p.upper() == q.upper():
                return p
    for scorer in (fuzz.WRatio, fuzz.token_set_ratio):
        match = process.extractOne(q, parks, scorer=scorer, score_cutoff=score_cutoff)
        if match:
            return match[0]
    if direct:
        return direct[0]
    return None


def suggest_parks(fd: FacilityData, query: str, n: int = 5) -> list[str]:
    parks = _all_park_names(fd)
    return [m[0] for m in process.extract(query, parks, scorer=fuzz.WRatio, limit=n)]


def compare_indoor_outdoor(fd: FacilityData) -> dict[str, Any]:
    vc = fd.raw["facility_t"].value_counts(dropna=False)
    return {str(k): int(v) for k, v in vc.items()}


def facility_diversity_regression(fd: FacilityData) -> dict[str, Any]:
    """LinearRegression: unique_types (x) → total_facilities (y), 80/20 split — matches milestone 2."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    ps = fd.park_summary.copy()
    if len(ps) < 8:
        return {"error": "Not enough parks to run a held-out regression."}
    x = ps[["unique_types"]].values
    y = ps["total_facilities"].values
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    r2 = float(r2_score(y_test, pred))
    rmse = float(mean_squared_error(y_test, pred) ** 0.5)
    return {
        "r2_test": round(r2, 4),
        "rmse_test": round(rmse, 4),
        "coefficient_unique_types": round(float(model.coef_[0]), 4),
        "intercept": round(float(model.intercept_), 4),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
    }
