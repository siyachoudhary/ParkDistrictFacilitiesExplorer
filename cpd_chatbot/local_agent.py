"""Heuristic Q&A when no API key is configured — still grounded in the same `tools` module."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from cpd_chatbot import tools as T
from cpd_chatbot.data import FacilityData

_WORD_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "ten": 10,
}


@dataclass
class LocalResponse:
    text: str
    table: Optional[pd.DataFrame] = None
    extra: Optional[dict[str, Any]] = None


def _parse_top_n(message: str) -> Optional[int]:
    m = re.search(r"\btop\s+(\d{1,2})\b", message, re.I)
    if m:
        return int(m.group(1))
    m = re.search(
        r"\b(top|most)\s+(?P<w>one|two|three|four|five|ten)\b", message, re.I
    )
    if m:
        return _WORD_NUM.get(m.group("w").lower(), 5)
    return None


def _wants_regression(m: str) -> bool:
    return bool(
        re.search(
            r"\b(r2|r\^2|regression|linear|rmse|correlation|diversity|coefficient|predict)\b", m, re.I
        )
    )


def _wants_cluster(m: str) -> bool:
    return bool(re.search(r"\b(cluster|k-?means|silhouette|grouping|segment)\b", m, re.I))


def _wants_proximity(low: str) -> bool:
    if re.search(
        r"\b(near me|nearby|around me|from my (?:home|address|location)|my location)\b",
        low,
        re.I,
    ):
        return True
    if re.search(
        r"\b(within|under|inside)\s+(?:a\s+|an\s+|the\s+)?(\d+(?:\.\d+)?|half|one|1)\s*(?:mi|mile|miles)\b",
        low,
        re.I,
    ):
        return True
    if re.search(
        r"\b(\d+(?:\.\d+)?|half|one)\s*(?:mi|mile|miles)\s+(?:radius|of|from|away)\b",
        low,
        re.I,
    ):
        return True
    if re.search(r"\b(mile|miles)\s+radius\b", low, re.I):
        return True
    if re.search(r"\b(closest|nearest)\b", low, re.I):
        return True
    if re.search(r"\b(radius)\b.*\b(mi|mile|miles)\b", low, re.I):
        return True
    return False


def _parse_radius_miles(low: str) -> Optional[float]:
    if re.search(r"half\s*(?:a\s*)?mile", low, re.I):
        return 0.5
    m = re.search(
        r"(?:within|under|inside|radius\s+of)\s+(?:a\s+|an\s+|the\s+)?(\d+(?:\.\d+)?)\s*(?:mi|mile|miles)\b",
        low,
        re.I,
    )
    if m:
        return float(m.group(1))
    m = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(?:mi|mile|miles)\b(?:\s+(?:radius|away|from|of))?",
        low,
        re.I,
    )
    if m:
        return float(m.group(1))
    return None


def _facility_keyword(low: str) -> Optional[str]:
    for kw in (
        "tennis",
        "pool",
        "basketball",
        "playground",
        "gym",
        "baseball",
        "soccer",
        "football",
        "spray",
        "track",
        "dog",
        "field",
        "softball",
        "fitness",
        "cultural",
        "golf",
        "volleyball",
        "handball",
        "hockey",
        "rowing",
        "skate",
    ):
        if kw in low:
            return kw
    return None


def _answer_proximity(
    fd: FacilityData,
    low: str,
    lat: float,
    lon: float,
) -> LocalResponse:
    kw = _facility_keyword(low)
    ft: Optional[str] = None
    if re.search(r"\bindoor\b", low, re.I):
        ft = "INDOOR"
    elif re.search(r"\boutdoor\b", low, re.I):
        ft = "OUTDOOR"
    elif re.search(r"\bspecial\b", low, re.I):
        ft = "SPECIAL"

    radius = _parse_radius_miles(low)
    wants_count = bool(re.search(r"\b(how many|count|number of|total)\b", low, re.I))
    wants_nearest = bool(re.search(r"\b(closest|nearest)\b", low, re.I))

    if wants_count:
        r = radius if radius is not None else 1.0
        res = T.facilities_within_radius(
            fd, lat, lon, r, facility_type=ft, facility_name_contains=kw
        )
        if res.get("error"):
            return LocalResponse(str(res["error"]))
        t = (
            f"Within **{res['radius_miles']}** mile(s) of your saved location: **{res['count']}** matching facility record(s)"
        )
        if ft:
            t += f" (`FACILITY_T` = **{ft}**)"
        if kw:
            t += f" (facility name contains “{kw}”)"
        t += "."
        if res.get("sample_truncated"):
            t += f" Showing the first **{len(res['sample'])}** rows below."
        df = pd.DataFrame(res["sample"]) if res["sample"] else None
        return LocalResponse(
            t,
            table=df,
            extra={"chart": "near_me", "_map": {"user": (lat, lon), "points": res["sample"]}},
        )

    if wants_nearest:
        n = 8
        nm = re.search(r"\btop\s+(\d{1,2})\b", low, re.I)
        if nm:
            n = min(30, max(1, int(nm.group(1))))
        res = T.nearest_facilities(
            fd, lat, lon, facility_name_contains=kw, facility_type=ft, n=n
        )
        if res.get("error"):
            return LocalResponse(res["error"])
        rows = res["results"]
        t = "**Closest** matches (distance in miles, geodesic):\n\n"
        t += "\n".join(
            f"{i+1}. **{r['park']}** — {r['facility_n']} **({r['facility_t']})** — **{r['distance_miles']}** mi"
            for i, r in enumerate(rows)
        )
        df = pd.DataFrame(rows)
        return LocalResponse(
            t,
            table=df,
            extra={"chart": "near_me", "_map": {"user": (lat, lon), "points": rows}},
        )

    if radius is not None:
        res = T.facilities_within_radius(
            fd, lat, lon, radius, facility_type=ft, facility_name_contains=kw
        )
        if res.get("error"):
            return LocalResponse(str(res["error"]))
        t = (
            f"Within **{res['radius_miles']}** mile(s): **{res['count']}** matching facility record(s)"
        )
        if ft:
            t += f" (`FACILITY_T` = **{ft}**)"
        if kw:
            t += f" (facility name contains “{kw}”)"
        t += ". Sample:"
        df = pd.DataFrame(res["sample"]) if res["sample"] else None
        return LocalResponse(
            t,
            table=df,
            extra={"chart": "near_me", "_map": {"user": (lat, lon), "points": res["sample"]}},
        )

    res = T.nearest_facilities(fd, lat, lon, facility_name_contains=kw, facility_type=ft, n=8)
    if res.get("error"):
        return LocalResponse(res["error"])
    rows = res["results"]
    t = "**Nearest** facilities to your saved location (up to 8):\n\n"
    t += "\n".join(
        f"{i+1}. **{r['park']}** — {r['facility_n']} **({r['facility_t']})** — **{r['distance_miles']}** mi"
        for i, r in enumerate(rows)
    )
    df = pd.DataFrame(rows)
    return LocalResponse(
        t,
        table=df,
        extra={"chart": "near_me", "_map": {"user": (lat, lon), "points": rows}},
    )


def answer_local(
    fd: FacilityData,
    user_message: str,
    user_location: Optional[tuple[float, float]] = None,
) -> LocalResponse:
    m = user_message.strip()
    low = m.lower()

    # Suggest / spellcheck park
    if re.search(r"\b(suggest|fuzzy|spell|typo|similar)\b.+\b(park|name)", low) or re.match(
        r"^names like\b", low
    ):
        q = re.sub(r"^(suggest|names like)[:\\s]*", "", low).strip(" ?.")
        if len(q) < 2:
            return LocalResponse("Please give part of a park name to search for (e.g. *Hamilton*).")
        sug = T.suggest_parks(fd, q, n=6)
        return LocalResponse("Close matches: " + "; ".join(sug))

    if _wants_regression(m):
        r = T.facility_diversity_regression(fd)
        if "error" in r:
            return LocalResponse(str(r["error"]))
        txt = (
            f"**Facility-diversity model** (milestone-2 style): `unique_types` → `total_facilities` per park, "
            f"80/20 train-test split (random_state=42).\n\n"
            f"- **Test R²** ≈ {r['r2_test']}\n"
            f"- **Test RMSE** ≈ {r['rmse_test']}\n"
            f"- **Coefficient** (per extra distinct facility-type category) ≈ {r['coefficient_unique_types']}\n\n"
            f"R² is modest in part because `unique_types` in this file is the count of *INDOOR/OUTDOOR/SPECIAL* values per park, "
            f"so it is discrete (often 1–3), which limits a straight line fit (as noted in your milestone write-up)."
        )
        return LocalResponse(txt)

    if _wants_cluster(m):
        ov = T.cluster_overview(fd)
        body = "\n".join(
            f"- **Cluster {c}** (examples): {', '.join(ov['example_parks'].get(c, []))}"
            for c in sorted(ov["example_parks"])
        )
        return LocalResponse(
            f"**K-means** (k={ov['k']}) on standardized `total_facilities` and `unique_types` per park — "
            f"**Silhouette** ≈ **{ov['silhouette']}** (k=3, random_state=42, n_init=10 — aligned with your notebook).\n\n"
            f"Parks per cluster: {ov['parks_per_cluster']}\n\n"
            f"{body}"
        )

    if _wants_proximity(low):
        if user_location is None:
            return LocalResponse(
                "**Distance questions need a saved address.** Enter your street address in the sidebar, click **Save location**, "
                "then ask about the closest facilities or how many are within a radius."
            )
        lat, lon = user_location
        return _answer_proximity(fd, low, lat, lon)

    if re.search(r"how many\s+unique\s+park", low) or (
        re.search(r"\b(number of|count)\s+parks?\b", low) and "facility" not in low
    ):
        return LocalResponse(
            f"There are **{fd.n_parks}** unique park names in the dataset (each row is one facility record at a location)."
        )

    if re.search(r"\bhow many\s+(rows?|records?|facilities?|lines?)\b", low) or re.match(
        r"^how large", low
    ):
        s = T.dataset_summary(fd)
        return LocalResponse(
            f"The table has **{s['rows']}** facility **records** and **{s['unique_parks']}** **unique parks**."
        )

    if "indoor" in low and "outdoor" in low:
        d = T.compare_indoor_outdoor(fd)
        df = pd.DataFrame(list(d.items()), columns=["facility_t", "count"])
        t = "Counts by `FACILITY_T` (indoor / outdoor / special):"
        for k, v in d.items():
            t += f"\n- **{k}**: {v} records"
        return LocalResponse(t, table=df)

    m_type = re.search(
        r"\b(indoor|outdoor|special)\b",
        low,
        re.I,
    )
    if m_type and re.search(r"how many|count|number", low):
        ft = m_type.group(1).upper()
        c = T.count_facilities(fd, facility_type=ft)
        return LocalResponse(f"**{ft}** facilities: **{c['count']}** records in the file.")

    top_n = _parse_top_n(m)
    wants_top = (top_n and re.search(r"\b(park|parks|facilit|facilities)\b", low)) or (
        re.search(r"\b(most|largest|biggest|greatest|top)\b", low)
        and re.search(r"\b(park|parks)\b", low)
        and re.search(r"\b(facilit|facilities|record|records|amenti)\b", low)
    )
    if wants_top:
        n = top_n or 5
        df = T.top_parks_by_facility_count(fd, n=n)
        t = f"Top **{n}** parks by number of facility **records** in this extract:\n\n" + "\n".join(
            f"{i+1}. **{row.park}** — {int(row.facility_records)}"
            for i, row in enumerate(df.itertuples())
        )
        return LocalResponse(t, table=df, extra={"chart": "top_parks"})

    m_park = re.search(
        r"(?:at|in)\s+the\s+([^(?\n)]+?)(?:\?|$)|(?:about|for)\s+park\s+([^?\n]+)(?:\?|$)|"
        r"^facilities (?:in|at)\s+([^\n?]+?)(?:\?|$)|"
        r"^what (?:is|'s|are)\s+(?:at|in)\s+([^\n?]+?)(?:\?|$)|"
        r"^what (?:is|'s) at\s+([^\n?]+?)(?:\?|$)|"
        r"what\s+facilities?\s+are\s+(?:at|in)\s+([^\n?]+?)(?:\?|$)",
        m,
        re.I,
    )
    if m_park and not re.search(r"cluster|indoor|outdoor|regression|compare", low):
        raw_q = (
            m_park.group(1)
            or m_park.group(2)
            or m_park.group(3)
            or m_park.group(4)
            or m_park.group(5)
            or m_park.group(6)
            or ""
        ).strip()
        raw_q = re.sub(
            r"^(the|park)\s+",
            "",
            raw_q,
            flags=re.I,
        ).strip(" .")
        if len(raw_q) > 1:
            info = T.list_facilities_at_park(fd, raw_q, limit=80)
            if "error" in info:
                t = f"{info['error']} Try: *{', '.join(info.get('candidates', []))}*."
                return LocalResponse(t)
            sample = info["facilities"][:20]
            df = pd.DataFrame(info["facilities"])
            t = f"**{info['park']}** — {info['n_records']} facility **records** (showing up to 20):\n\n"
            t += "\n".join(
                f"- {x.get('facility_n') or '—'} **({x.get('facility_t') or '—'})**" for x in sample
            )
            if info["n_records"] > 20:
                t += f"\n\n_…{info['n_records'] - 20} more_"
            return LocalResponse(t, table=df, extra={"park": info["park"]})

    m_q = re.search(
        r"(?:search|find)\s+(?:for\s+)?(.+?)(?:\s+in\s+park|\s+at\s+)?(?:\?|$)", low
    ) or re.search(
        r"\b(pools?|tennis|basketball|gym|playground|field|dog|spray|track|baseball|soccer|football)\b",
        low,
    )
    if m_q:
        if m_q.lastindex and m_q.lastindex >= 1:
            g1 = m_q.group(1)
            key = g1.strip(" ?") if g1 is not None else m_q.group(0)
        else:
            key = m_q.group(0)
        in_p = None
        m_in = re.search(r"in park\s+([^?\n]+)", low)
        if m_in:
            in_p = m_in.group(1).strip()
        df = T.search_facilities(fd, key, in_park=in_p, limit=25)
        if df.empty:
            return LocalResponse(
                f"No facilities matched *{key}*"
                + (f" in that park" if in_p else "")
                + "."
            )
        t = f"**{len(df)}** match(es) (max 25 shown) for *{key}*:\n\n" + "\n".join(
            f"- **{r.park}** — {r.facility_n} **({r.facility_t})**" for r in df.itertuples()
        )
        return LocalResponse(t, table=df, extra={"chart": "search"})

    m_cl = re.search(
        r"cluster (?:of|for)\s+([^\n?]+)|which cluster is\s+([^\n?]+?)(?:\?|$)", low, re.I
    )
    if m_cl:
        q = (m_cl.group(1) or m_cl.group(2) or "").strip(" .?")
        pc = T.park_cluster(fd, q)
        if "error" in pc:
            return LocalResponse(
                f"{pc['error']} Suggestions: {', '.join(pc.get('candidates', []))}."
            )
        return LocalResponse(
            f"**{pc['park']}** is in **cluster {pc['cluster']}** with **{pc['total_facilities']}** facility "
            f"records and **{pc['unique_types']}** distinct `FACILITY_T` values at that park."
        )

    if re.search(r"\bhelp\b|example", low):
        return LocalResponse(
            "Try one of these:\n\n"
            "• *How many facility records are in the file? How many unique parks?*\n"
            "• *Indoor vs outdoor — compare counts.*\n"
            "• *Top 8 parks by number of facilities.*\n"
            "• *What is at Hamlin park?* (fuzzy name match)\n"
            "• *K-means clusters and silhouette score* \n"
            "• *Regression: diversity vs total facilities* \n"
            "• *Search tennis*\n"
            "• *Closest tennis court* (after saving your address)\n"
            "• *How many indoor facilities within 1 mile of me?*\n\n"
            "Set an **OpenAI API key** in the sidebar for flexible natural-language Q&A; "
            "the app still uses the same on-disk data for all numbers."
        )

    return LocalResponse(
        "I’m not sure how to map that to the built-in heuristics. **Examples:** ask for counts, *top N parks*, "
        "*indoor vs outdoor*, *what’s at [park name]*, *search pool*, *clustering*, *regression*, or *help*. "
        "For open-ended phrasing, add an **OpenAI API key** in the sidebar to enable tool-based answers."
    )
