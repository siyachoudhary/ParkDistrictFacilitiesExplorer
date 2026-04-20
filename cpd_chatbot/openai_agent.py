"""Optional OpenAI tool-calling path — answers use the same analytics as the notebooks."""

from __future__ import annotations

import json
from typing import Any, Optional

from openai import OpenAI

from cpd_chatbot import tools as T
from cpd_chatbot.data import FacilityData

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "dataset_summary",
            "description": "High-level stats: row count, unique parks, missing values, list of facility type categories, silhouette score for k-means.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_facilities",
            "description": "Count facility records with optional filters by facility type (INDOOR/OUTDOOR/SPECIAL), facility name substring, or park name substring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "facility_type": {"type": "string", "description": "INDOOR, OUTDOOR, or SPECIAL"},
                    "facility_name_contains": {"type": "string"},
                    "park_name_contains": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "facility_type_breakdown",
            "description": "Counts of records per FACILITY_T (indoor vs outdoor vs special).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_parks",
            "description": "Parks with the most facility records.",
            "parameters": {
                "type": "object",
                "properties": {"n": {"type": "integer", "description": "Number of parks to return (default 10, max 50)"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_facilities_at_park",
            "description": "List facilities for a specific park; accepts approximate park name.",
            "parameters": {
                "type": "object",
                "properties": {"park_query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["park_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_facilities",
            "description": "Search facility names or park names for a text substring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "in_park": {"type": "string", "description": "Optional: restrict to one park (fuzzy match)"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cluster_overview",
            "description": "K-means (k=3) on park-level total_facilities and unique_types: silhouette, per-cluster means, which parks are in which cluster.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "park_cluster",
            "description": "Which k-means cluster a specific park is in, with its facility counts.",
            "parameters": {
                "type": "object",
                "properties": {"park_query": {"type": "string"}},
                "required": ["park_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_indoor_outdoor",
            "description": "Convenience wrapper: record counts for each FACILITY_T category.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diversity_regression",
            "description": "Linear regression: unique facility-type diversity (x) vs total facility records per park (y), with 80/20 test R² and RMSE (milestone-2 method).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_park_names",
            "description": "Fuzzy list of park names for a user phrase when unsure of spelling.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "n": {"type": "integer", "description": "Max suggestions, default 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nearest_from_saved_location",
            "description": (
                "Find the closest facility rows to the user's saved home address (set in the app sidebar). "
                "Uses great-circle distance in miles. Optional filter by facility name substring (e.g. tennis) or FACILITY_T (INDOOR/OUTDOOR/SPECIAL)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "facility_name_contains": {
                        "type": "string",
                        "description": "Substring to match against FACILITY_N, e.g. tennis, pool",
                    },
                    "facility_type": {"type": "string", "description": "INDOOR, OUTDOOR, or SPECIAL"},
                    "n": {"type": "integer", "description": "How many nearest rows to return (default 8, max 30)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_within_radius_saved_location",
            "description": (
                "Count facilities within a radius in miles of the user's saved home location. "
                "Optional filters: facility type and facility name substring."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "radius_miles": {"type": "number", "description": "Radius in miles (e.g. 1, 2, 0.5)"},
                    "facility_type": {"type": "string"},
                    "facility_name_contains": {"type": "string"},
                },
                "required": ["radius_miles"],
            },
        },
    },
]


def _dispatch(
    fd: FacilityData,
    name: str,
    args: dict,
    user_location: Optional[tuple[float, float]] = None,
) -> str:
    if name == "dataset_summary":
        return json.dumps(T.dataset_summary(fd), default=str)
    if name == "count_facilities":
        return json.dumps(T.count_facilities(fd, **{k: v for k, v in args.items() if v is not None}))
    if name == "facility_type_breakdown":
        return T.facility_type_breakdown(fd).to_json(orient="records")
    if name == "top_parks":
        n = int(args.get("n") or 10)
        return T.top_parks_by_facility_count(fd, n=n).to_json(orient="records")
    if name == "list_facilities_at_park":
        return json.dumps(
            T.list_facilities_at_park(fd, args.get("park_query", ""), limit=int(args.get("limit") or 200)),
            default=str,
        )
    if name == "search_facilities":
        return T.search_facilities(
            fd,
            args.get("query", ""),
            in_park=args.get("in_park"),
            limit=int(args.get("limit") or 30),
        ).to_json(orient="records")
    if name == "cluster_overview":
        return json.dumps(T.cluster_overview(fd), default=str)
    if name == "park_cluster":
        return json.dumps(T.park_cluster(fd, args.get("park_query", "")), default=str)
    if name == "compare_indoor_outdoor":
        return json.dumps(T.compare_indoor_outdoor(fd), default=str)
    if name == "diversity_regression":
        return json.dumps(T.facility_diversity_regression(fd), default=str)
    if name == "suggest_park_names":
        return json.dumps(T.suggest_parks(fd, args.get("query", ""), n=int(args.get("n") or 5)))
    if name == "nearest_from_saved_location":
        if not user_location:
            return json.dumps(
                {"error": "No saved address. The user must enter an address in the sidebar and save their location first."}
            )
        lat, lon = user_location
        return json.dumps(
            T.nearest_facilities(
                fd,
                lat,
                lon,
                facility_name_contains=args.get("facility_name_contains"),
                facility_type=args.get("facility_type"),
                n=int(args.get("n") or 8),
            ),
            default=str,
        )
    if name == "count_within_radius_saved_location":
        if not user_location:
            return json.dumps(
                {"error": "No saved address. The user must enter an address in the sidebar and save their location first."}
            )
        lat, lon = user_location
        return json.dumps(
            T.facilities_within_radius(
                fd,
                lat,
                lon,
                float(args.get("radius_miles", 1)),
                facility_type=args.get("facility_type"),
                facility_name_contains=args.get("facility_name_contains"),
            ),
            default=str,
        )
    return json.dumps({"error": f"Unknown tool: {name}"})


def run_openai_chat(
    fd: FacilityData,
    user_text: str,
    *,
    api_key: str,
    user_location: Optional[tuple[float, float]] = None,
    model: str = "gpt-4o-mini",
) -> str:
    client = OpenAI(api_key=api_key)
    loc_hint = ""
    if user_location:
        lat, lon = user_location
        loc_hint = (
            f" The user has saved a home location (lat={lat:.5f}, lon={lon:.5f}). "
            "Use nearest_from_saved_location and count_within_radius_saved_location for distance questions; "
            "those tools use the saved coordinates."
        )
    else:
        loc_hint = (
            " The user may not have saved a home address. If they ask about distance, nearest, or radius, "
            "tell them to enter an address in the sidebar and click Save location."
        )
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are an analyst for the Chicago Park District facilities open dataset. "
                "Call tools to get exact numbers; never invent statistics. "
                "Explain results clearly, mention caveats (e.g. one row = one facility location record). "
                "If tools return JSON, synthesize a concise answer. "
                "Data spans Chicago parks: columns include park name, facility name, facility type (indoor/outdoor/special), coordinates."
                + loc_hint
            ),
        },
        {"role": "user", "content": user_text},
    ]
    for _ in range(8):
        res = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SPECS, tool_choice="auto")
        msg = res.choices[0].message
        if msg.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
                }
            )
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                out = _dispatch(fd, tc.function.name, args, user_location)
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": out})
            continue
        return msg.content or ""
    return "I could not complete the request within the tool-call budget."
