"""Load and enrich the Chicago Park District facilities CSV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass
class FacilityData:
    """Holds the working DataFrame and park-level cluster assignments."""

    raw: pd.DataFrame
    park_summary: pd.DataFrame
    silhouette: float
    k_clusters: int
    source_path: str
    n_rows: int
    n_parks: int


def load_facilities(csv_path: Optional[str | Path] = None) -> FacilityData:
    path = Path(csv_path) if csv_path else _project_root() / "CPD_Facilities_20260322.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    # Drop empty rows if any
    raw = raw.dropna(how="all")
    for col in ("park", "park_no", "facility_n", "facility_t", "x_coord", "y_coord"):
        if col in raw.columns:
            raw[col] = raw[col].astype(str).str.strip()
    raw = raw.replace({"nan": np.nan, "": np.nan})

    park_summary = (
        raw.groupby("park", dropna=False)
        .agg(
            total_facilities=("facility_t", "count"),
            unique_types=("facility_t", "nunique"),
        )
        .reset_index()
    )

    features = ["total_facilities", "unique_types"]
    k = 3
    scaler = StandardScaler()
    X = scaler.fit_transform(park_summary[features])
    if len(park_summary) < k:
        park_summary["cluster"] = 0
        sil = 0.0
    else:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        park_summary["cluster"] = km.fit_predict(X)
        sil = float(silhouette_score(X, park_summary["cluster"]))

    return FacilityData(
        raw=raw,
        park_summary=park_summary,
        silhouette=sil,
        k_clusters=k,
        source_path=str(path.resolve()),
        n_rows=len(raw),
        n_parks=raw["park"].nunique(),
    )
