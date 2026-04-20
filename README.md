# Park District Facilities Explorer

A **Streamlit chatbot** for exploring the City of Chicago’s **Chicago Park District facilities** dataset. You ask questions in natural language; answers are **computed from your local CSV** (counts, filters, clustering, regression, and distance-based “near me” queries)—not invented by the model.

**Data source:** [Parks – Chicago Park District Facilities (current)](https://data.cityofchicago.org/Parks-Recreation/Parks-Chicago-Park-District-Facilities-current-/5yyk-qt9y) on the Chicago Data Portal.

---

## What this application does

The app loads facility records from the exported CSV (each row is typically one facility location with park name, facility name, facility type, and coordinates). It provides:

### Interactive Q&A

- **General exploration:** total rows, unique parks, indoor vs outdoor vs special counts, top parks by number of facility records, search by facility name (e.g. tennis, pool).
- **Park-level detail:** list facilities at a named park with **fuzzy matching** on park names (so spelling does not have to be exact).
- **Analysis aligned with coursework notebooks:**
  - **K-means (k = 3)** on park-level `total_facilities` and `unique_types`, with **silhouette score** and cluster descriptions.
  - **Linear regression** of `total_facilities` on `unique_types` per park (train/test split, R² and RMSE), matching the milestone-2 style analysis.

### “Near me” / proximity (optional)

After you **save a street address** in the sidebar, the app **geocodes** it (OpenStreetMap via [geopy](https://geopy.readthedocs.io/)) and can answer:

- **Closest / nearest** facilities (e.g. closest tennis-related rows), with distances in **geodesic miles** (straight-line on the Earth, not driving time).
- **Counts within a radius** (e.g. how many **indoor** facilities within **1 mile**).

Distances use **WGS84** coordinates from the dataset’s `x_coord` / `y_coord` fields (longitude / latitude).

### Two answer modes

1. **Built-in heuristics (default)** — Pattern-based routing to the same analytics functions; works offline except for geocoding when you use a saved address.
2. **OpenAI (optional)** — If you enable it and provide an API key, the app uses **tool calling** so the model **only explains** results; **numbers still come from the same tools** on your file.

### UI

- Chat-style interface with **example prompts** in the sidebar.
- Optional **charts** (e.g. Plotly bar charts for top parks or search breakdowns, a small **map-style scatter** for proximity results).
- Green-themed styling and a **data source** citation in the sidebar.

---

## Requirements

- Python 3.10+ recommended  
- Dependencies listed in `requirements.txt` (including `streamlit`, `pandas`, `scikit-learn`, `plotly`, `rapidfuzz`, `geopy`, and `openai` for optional LLM mode).

---

## How to run

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`). Place `CPD_Facilities_20260322.csv` in the project root (or adjust the path in `cpd_chatbot/data.py`).

---

## Project layout (high level)

| Path | Purpose |
|------|---------|
| `app.py` | Streamlit UI, session state, chat loop |
| `cpd_chatbot/data.py` | Load CSV, park-level aggregation, K-means + silhouette |
| `cpd_chatbot/tools.py` | Analytics and proximity helpers |
| `cpd_chatbot/local_agent.py` | Offline pattern matching for common questions |
| `cpd_chatbot/openai_agent.py` | Optional OpenAI tool calls into the same tools |
| `cpd_chatbot/geo.py` | Address geocoding |
| `tests/test_cpd.py` | Automated checks on loaders and tools |
| `.streamlit/config.toml` | Theme (colors, fonts) |

---

## Testing

```bash
pytest tests/test_cpd.py -v
```

---

## Limitations and notes

- **Geocoding** requires network access and uses Nominatim; use responsibly (rate limits apply).
- **Proximity** is **straight-line distance**, not routing along streets.
- Facility **“type”** diversity in clustering/regression follows the `FACILITY_T` field (e.g. INDOOR / OUTDOOR / SPECIAL), as in the original analysis notebooks.

If you use this for a course or report, cite the **Chicago Data Portal** dataset URL above and describe your CSV snapshot date.
