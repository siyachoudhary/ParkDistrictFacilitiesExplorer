"""
Chicago Park District facilities chatbot — Streamlit UI.

Run from project root:
    streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cpd_chatbot.data import load_facilities
from cpd_chatbot.geo import geocode_address
from cpd_chatbot.local_agent import answer_local
from cpd_chatbot.openai_agent import run_openai_chat

DATA_URL = "https://data.cityofchicago.org/Parks-Recreation/Parks-Chicago-Park-District-Facilities-current-/5yyk-qt9y"

# CSS: user messages on the right, assistant on the left; green chat bubbles and accents.
# Selectors follow Streamlit’s chat DOM (see https://github.com/streamlit/streamlit/issues/13441).
_CHAT_STYLES = """
<style>
  :root {
    --cpd-green-900: #1b4332;
    --cpd-green-800: #2d6a4f;
    --cpd-green-600: #40916c;
    --cpd-green-500: #52b788;
    --cpd-green-300: #95d5b2;
    --cpd-green-200: #b7e4c7;
    --cpd-green-100: #d8f3dc;
    --cpd-green-50: #f1faee;
  }
  /* User: avatar + bubble on the right */
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    display: flex !important;
    flex-direction: row-reverse !important;
    align-items: flex-start !important;
    width: 100% !important;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] {
    text-align: right !important;
    background: linear-gradient(160deg, var(--cpd-green-100) 0%, var(--cpd-green-200) 100%) !important;
    border: 1px solid var(--cpd-green-500) !important;
    border-radius: 1rem 1rem 0.25rem 1rem !important;
    padding: 0.7rem 1rem !important;
    margin-bottom: 0.25rem !important;
    color: var(--cpd-green-900) !important;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] p,
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] li {
    text-align: right !important;
  }
  /* Assistant: left, subtle green panel */
  [data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"]))
    [data-testid="stChatMessageContent"] {
    text-align: left !important;
    background: var(--cpd-green-50) !important;
    border-left: 4px solid var(--cpd-green-800) !important;
    border-radius: 0.25rem 1rem 1rem 1rem !important;
    padding: 0.7rem 1rem !important;
    margin-bottom: 0.25rem !important;
    color: var(--cpd-green-900) !important;
  }
  /* Chat input focus ring */
  [data-testid="stChatInput"] textarea:focus {
    border-color: var(--cpd-green-800) !important;
    box-shadow: 0 0 0 1px var(--cpd-green-600) !important;
  }
  [data-testid="stChatInput"] {
    border-color: var(--cpd-green-300) !important;
  }
</style>
"""


def _inject_theme_css() -> None:
    st.html(_CHAT_STYLES)


st.set_page_config(
    page_title="CPD Facilities Chatbot",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading dataset…")
def get_data():
    return load_facilities()


def _fig_from_extra(fd, extra: dict[str, Any] | None):
    if not extra:
        return None
    kind = extra.get("chart")
    if kind == "top_parks" and extra.get("_df") is not None:
        dfp = extra["_df"].head(12).copy()
        s = dfp.set_index("park")["facility_records"]
        fig = px.bar(
            s,
            orientation="h",
            labels={"value": "Facility records", "park": "Park"},
            title="Top parks by facility record count",
            color_discrete_sequence=["#2d6a4f"],
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=420,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        fig.update_traces(marker_line_width=0)
        return fig
    if kind == "search" and extra.get("_df") is not None:
        dfp = extra["_df"].groupby("park").size().reset_index(name="n")
        if dfp.empty:
            return None
        tail = dfp.sort_values("n", ascending=True).tail(15)
        fig = px.bar(
            tail,
            x="n",
            y="park",
            orientation="h",
            labels={"n": "Matches", "park": "Park"},
            title="Matches by park (sample)",
            color_discrete_sequence=["#40916c"],
        )
        fig.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
        fig.update_traces(marker_line_width=0)
        return fig
    if kind == "near_me" and extra.get("_map"):
        mp = extra["_map"]
        u_lat, u_lon = mp["user"]
        pts = mp.get("points") or []
        if not pts:
            return None
        dfp = pd.DataFrame(pts)
        if "lat" not in dfp.columns or "lon" not in dfp.columns:
            return None
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=dfp["lon"],
                y=dfp["lat"],
                mode="markers",
                marker=dict(size=10, color="#2d6a4f"),
                text=dfp["park"].astype(str) if "park" in dfp.columns else dfp.get("facility_n", ""),
                hovertemplate="%{text}<br>%{x:.4f}, %{y:.4f}<extra></extra>",
                name="Facilities",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[u_lon],
                y=[u_lat],
                mode="markers",
                marker=dict(size=14, color="#c1121f", symbol="circle", line=dict(width=2, color="#1b4332")),
                name="Your location",
                hovertemplate="You<br>%{x:.4f}, %{y:.4f}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Map preview (lon / lat, WGS84)",
            height=420,
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            yaxis=dict(scaleanchor="x", scaleratio=1),
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        )
        return fig
    return None


def _compute_turn(
    fd,
    prompt: str,
    use_api: bool,
    api_key: str,
    user_location: tuple[float, float] | None,
) -> tuple[str, object | None, object | None]:
    key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    if use_api and key:
        try:
            return (
                run_openai_chat(fd, prompt, api_key=key, user_location=user_location),
                None,
                None,
            )
        except Exception as e:
            loc = answer_local(fd, prompt, user_location=user_location)
            extra: dict = dict(loc.extra or {})
            if loc.table is not None and extra.get("chart") in ("top_parks", "search"):
                extra["_df"] = loc.table
            return (
                f"**Error calling OpenAI:** {e}\n\n**Local result:**\n\n{loc.text}",
                _fig_from_extra(fd, extra),
                loc.table,
            )
    loc = answer_local(fd, prompt, user_location=user_location)
    extra = dict(loc.extra or {})
    if loc.table is not None and extra.get("chart") in ("top_parks", "search"):
        extra["_df"] = loc.table
    return (loc.text, _fig_from_extra(fd, extra), loc.table)


def main():
    _inject_theme_css()
    fd = get_data()

    with st.sidebar:
        st.header("About")
        st.markdown(
            f"**Source:** [Chicago Data Portal — Park District facilities (current)]({DATA_URL}).\n\n"
            # f"**Local file:** `{os.path.basename(fd.source_path)}` — **{fd.n_rows:,}** rows, **{fd.n_parks:,}** parks."
        )
        st.divider()
        st.subheader("Your location")
        st.caption("For **closest** / **within X miles** questions, geocode your address (OpenStreetMap).")
        addr = st.text_input(
            "Street address",
            key="home_address_input",
            placeholder="e.g. 1234 N Western Ave",
            help="Saved only in this browser session. Used only to compute distance to facility coordinates.",
        )
        if st.button("Save location", type="primary"):
            if not (addr or "").strip():
                st.session_state.home_geo_error = "Enter an address first."
            else:
                gr = geocode_address(addr.strip())
                if gr.get("ok"):
                    st.session_state.home_lat = gr["lat"]
                    st.session_state.home_lon = gr["lon"]
                    st.session_state.home_label = gr.get("display_name", addr)
                    st.session_state.home_geo_error = None
                else:
                    st.session_state.home_geo_error = gr.get("error", "Geocoding failed.")
                    st.session_state.home_lat = None
                    st.session_state.home_lon = None
        if st.session_state.get("home_lat") is not None and st.session_state.get("home_lon") is not None:
            lbl = str(st.session_state.get("home_label", "Saved location"))
            st.success(f"Using: {lbl}" if len(lbl) <= 140 else f"Using: {lbl[:137]}…")
        elif st.session_state.get("home_geo_error"):
            st.warning(st.session_state.home_geo_error)
        st.divider()
        # use_api = st.checkbox("Use OpenAI for open-ended questions", value=False)
        # api_key = st.text_input(
        #     "OpenAI API key (optional if `OPENAI_API_KEY` is set)",
        #     type="password",
        #     help="Key stays in this session only; all statistics still come from your CSV.",
        # )
        # st.divider()
        st.subheader("Example prompts")
        for ex in [
            "How many facility records and how many unique parks?",
            "Compare indoor vs outdoor counts.",
            "Top 10 parks by number of facilities.",
            "What facilities are at Hamlin park?",
            "K-means clustering and silhouette score.",
            "Linear regression: diversity vs total facilities (R² and RMSE).",
            "Search tennis",
            "Closest tennis court (save address first)",
            "How many indoor facilities within 1 mile of me?",
        ]:
            st.caption(ex)

    st.title("Chicago Park District facilities")
    st.caption(
        "Ask questions about the park district facilities in the Chicago land area."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "I answer **data-backed** questions about Chicago Park District **facilities**: "
                    "counts, **indoor / outdoor / special** mix, **top parks**, what is at a **named park** (fuzzy name match), "
                    "and **distance** questions (**closest** / **within X miles**) after you **save your address** in the sidebar. "
                    "Enable **OpenAI** for flexible wording; tools still read only from your CSV."
                ),
            }
        ]

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("figure"):
                st.plotly_chart(m["figure"], use_container_width=True)
            if m.get("table") is not None:
                st.dataframe(m["table"], use_container_width=True, hide_index=True)

    if prompt := st.chat_input("Ask about parks, facilities, or your analysis…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        lat, lon = st.session_state.get("home_lat"), st.session_state.get("home_lon")
        user_loc = (float(lat), float(lon)) if lat is not None and lon is not None else None
        text, fig, tbl = _compute_turn(fd, prompt, use_api, api_key, user_loc)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": text,
                "figure": fig,
                "table": tbl,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
