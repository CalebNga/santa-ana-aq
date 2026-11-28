"""
California Air Quality Dashboard - Johns Hopkins (JHU CSSE) style, built with Streamlit.

Layout (same structure as the JHU COVID-19 dashboard):
  left   : headline number + ranked list + last-updated box
  center : full-height dark map + tabs that switch what the circles show + info boxes
  right  : cleanest-air list + biggest-change list + hourly bar chart

Run locally:  python -m streamlit run app_jhu.py
"""
import altair as alt
import folium
import pandas as pd
import requests
import streamlit as st
from folium.plugins import Geocoder
from streamlit_folium import st_folium

# ---------------------------------------------------------------
# DATA: EPA AirNow, last 24 hours, all of California
# ---------------------------------------------------------------
URL = ("https://services.arcgis.com/cJ9YHowT8TU7DUyn/ArcGIS/rest/services/"
       "Air_Now_Monitor_Data_Public/FeatureServer/0/query")
BBOX = "-124.5,32.4,-114.1,42.1"   # California
PAGE = 2000                         # the service returns at most ~2000 rows per request


@st.cache_data(ttl=3600)
def load_data() -> pd.DataFrame:
    rows, offset = [], 0
    while True:   # page through results (California x 24 hours is many rows)
        params = {
            "where": "1=1", "geometry": BBOX,
            "geometryType": "esriGeometryEnvelope", "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "SiteName,OZONEPM_AQI,PM25_AQI,OZONE_AQI,ValidTime",
            "outSR": 4326, "f": "json",
            "resultOffset": offset, "resultRecordCount": PAGE,
        }
        r = requests.get(URL, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        feats = js.get("features", [])
        for f in feats:
            a = f["attributes"]
            g = f.get("geometry") or {}
            a["lon"], a["lat"] = g.get("x"), g.get("y")
            rows.append(a)
        if not js.get("exceededTransferLimit") or not feats:
            break
        offset += len(feats)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ValidTime"] = (pd.to_datetime(df["ValidTime"], unit="ms", utc=True)
                         .dt.tz_convert("America/Los_Angeles"))
    for c in ["OZONEPM_AQI", "PM25_AQI", "OZONE_AQI"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = pd.NA
    df["SiteName"] = df["SiteName"].fillna("").replace("", "Unnamed station")
    return df


# ---------------------------------------------------------------
# AQI categories (EPA colors)
# ---------------------------------------------------------------
CATS = [
    (50, "Good", "#00E400"),
    (100, "Moderate", "#FFFF00"),
    (150, "Unhealthy for Sensitive Groups", "#FF7E00"),
    (200, "Unhealthy", "#FF0000"),
    (300, "Very Unhealthy", "#8F3F97"),
    (9999, "Hazardous", "#7E0023"),
]


def cat(aqi):
    if pd.isna(aqi):
        return "No data", "#777777"
    for lim, name, hexc in CATS:
        if aqi <= lim:
            return name, hexc





ADVICE = {  # short health advice per category (summarized from EPA AQI guidance)
    "Good": "Air is clean. A good day to be active outside.",
    "Moderate": "Acceptable for most people. Unusually sensitive people may want to ease off long or hard outdoor activity.",
    "Unhealthy for Sensitive Groups": "Children, older adults, and people with asthma, heart or lung disease should cut back on long or hard outdoor activity.",
    "Unhealthy": "Everyone should reduce long or hard outdoor activity; sensitive groups should avoid it.",
    "Very Unhealthy": "Everyone should avoid long or hard outdoor activity.",
    "Hazardous": "Everyone should avoid outdoor activity.",
    "No data": "No current readings in this area.",
}
FIELDS = {"Overall AQI": "OZONEPM_AQI", "PM2.5 AQI": "PM25_AQI", "Ozone AQI": "OZONE_AQI"}


def fmt(v):
    return "–" if pd.isna(v) else f"{int(v)}"


def ranked_rows(frame, field, two_line=False):
    """HTML rows: colored AQI number + station name (JHU list style)."""
    f = frame.dropna(subset=[field]).sort_values(field, ascending=False)
    out = []
    for r in f.itertuples():
        v = getattr(r, field)
        color = cat(v)[1]
        if two_line:
            out.append(f'<div class="row"><span style="color:{color};font-weight:700">AQI {int(v)}</span>'
                       f'<br><span class="name">{r.SiteName}</span></div>')
        else:
            out.append(f'<div class="row"><b style="color:{color}">{int(v)}</b> '
                       f'<span class="name">{r.SiteName}</span></div>')
    return "".join(out) or '<div class="note">No stations in view.</div>'


# ---------------------------------------------------------------
# PAGE STYLE: black background, gray-bordered panels, no gaps (JHU look)
# ---------------------------------------------------------------
st.set_page_config(page_title="California Air Quality Dashboard", layout="wide")
st.markdown("""
<style>
  .stApp {background:#000;}
  header[data-testid="stHeader"] {background:#000;}
  .block-container {padding:2.6rem 0.8rem 0 0.8rem; max-width:100%;}
  div[data-testid="stHorizontalBlock"] {gap:0.4rem;}
  div[data-testid="stVerticalBlock"] {gap:0.4rem;}
  .panel {background:#1c1c1c; border:1px solid #3a3a3a; padding:6px 10px; text-align:center;}
  .label {color:#ddd; font-size:0.85rem; text-align:center;}
  .big {font-size:2.4rem; font-weight:700; line-height:1.1; text-align:center;}
  .row {border-bottom:1px solid #333; padding:3px 2px; font-size:0.88rem; text-align:left;}
  .row b {display:inline-block; min-width:36px;}
  .name {color:#eee;}
  .head {background:#1c1c1c; border:1px solid #3a3a3a; color:#fff; padding:4px 12px;
         font-size:1.25rem;}
  .note {color:#aaa; font-size:0.78rem; text-align:left;}
  .note a {color:#4FC3F7;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background:#1c1c1c; border-color:#3a3a3a !important;
         border-radius:0 !important;}
  div[role="radiogroup"] {justify-content:center;}
</style>
""", unsafe_allow_html=True)

df = load_data()
if df.empty:
    st.error("No data returned from AirNow. Try again later.")
    st.stop()

latest = (df.sort_values("ValidTime")
            .groupby("SiteName", as_index=False).tail(1)
            .reset_index(drop=True))
updated = df["ValidTime"].max()

def reset_view():
    """Clear the search box and the clicked bar, and send the map back to all of California."""
    st.session_state["search"] = None
    st.session_state["chart_ver"] = st.session_state.get("chart_ver", 0) + 1   # new chart = no selection
    st.session_state["go_home"] = True
    st.session_state["selected"] = None


h1, h2, h3 = st.columns([3.2, 1, 0.42])
h1.markdown('<div class="head">California Air Quality Dashboard · EPA AirNow monitoring stations</div>',
            unsafe_allow_html=True)
searched = h2.selectbox("Search a station", sorted(latest["SiteName"].unique()), index=None,
                        placeholder="🔍 Search a station…", label_visibility="collapsed",
                        key="search")
h3.button("↺ Reset view", on_click=reset_view, use_container_width=True)
chart_key = f"hour_chart_{st.session_state.get('chart_ver', 0)}"
map_key = f"map_{st.session_state.get('chart_ver', 0)}"

left, center, right = st.columns([1.05, 3.1, 2.25])

# ---------------- CENTER: map + "tabs" (like Cumulative / Active / Incidence) ----------------
with center:
    map_slot = st.container()          # filled after we know which tab is selected
    metric = st.radio("Map shows", list(FIELDS), horizontal=True, label_visibility="collapsed")
    field = FIELDS[metric]

# ONE selected station, set by whatever the user used last: search box, bar click, map click
ss = st.session_state
bar_pick = None
sel = ss.get(chart_key)
if sel and sel.get("selection", {}).get("pick"):
    bar_pick = sel["selection"]["pick"][0].get("SiteName")
if searched and searched != ss.get("prev_search"):
    ss["selected"] = searched
if bar_pick and bar_pick != ss.get("prev_bar"):
    ss["selected"] = bar_pick
ss["prev_search"], ss["prev_bar"] = searched, bar_pick
picked = ss.get("selected")
picked_row = latest[latest["SiteName"] == picked].head(1) if picked else latest.iloc[0:0]

with map_slot:
    m = folium.Map(location=[36.9, -119.4], zoom_start=6, control_scale=True,
                   tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                          "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"),
                   attr="Esri, HERE, Garmin, © OpenStreetMap contributors")
    for r in latest.itertuples():
        v = getattr(r, field)
        cname, color = cat(v)
        folium.CircleMarker(
            location=[r.lat, r.lon],
            radius=3 if pd.isna(v) else max(4, min(v / 5, 28)),     # size by value
            color=color, weight=1, fill=True, fill_color=color,
            fill_opacity=0.25 if pd.isna(v) else 0.7,
            popup=folium.Popup(f"<b>{r.SiteName}</b><br>{metric}: {fmt(v)}<br>{cname}",
                               max_width=220),
        ).add_to(m)
    Geocoder(collapsed=True, add_marker=False, position="topright").add_to(m)   # search places
    fly_to, fly_zoom = None, None
    if st.session_state.pop("go_home", False):          # Reset button: back to California
        fly_to, fly_zoom = [36.9, -119.4], 6
    if len(picked_row):
        pr = picked_row.iloc[0]
        folium.CircleMarker([pr.lat, pr.lon], radius=32, color="#ffffff", weight=3,
                            fill=False, dash_array="6",
                            tooltip=f"Selected: {pr.SiteName}").add_to(m)
        fly_to, fly_zoom = [pr.lat, pr.lon], 10
    out = st_folium(m, height=585, use_container_width=True, key=map_key,
                    returned_objects=["bounds", "last_object_clicked"],
                    center=fly_to, zoom=fly_zoom)

# Map click: find the station that was clicked and make it the selected station
clk = (out or {}).get("last_object_clicked")
if clk and clk != ss.get("prev_click"):
    ss["prev_click"] = clk
    d = (latest["lat"] - clk["lat"]) ** 2 + (latest["lon"] - clk["lng"]) ** 2
    if len(d) and d.min() < 0.01:
        ss["selected"] = latest.loc[d.idxmin(), "SiteName"]
        st.rerun()          # redraw so the cards and chart show this station

# Filter everything to the map view (like ArcGIS "filter by map extent")
b = (out or {}).get("bounds")
if b and b.get("_southWest") and b.get("_northEast"):
    s_, w_ = b["_southWest"]["lat"], b["_southWest"]["lng"]
    n_, e_ = b["_northEast"]["lat"], b["_northEast"]["lng"]
    view = latest[latest["lat"].between(s_, n_) & latest["lon"].between(w_, e_)]
else:
    view = latest
view_df = df[df["SiteName"].isin(view["SiteName"])]

# ---------------- LEFT: headline + ranked list + last updated ----------------
with left:
    top = view[field].max()
    st.markdown(f'<div class="panel"><div class="label">Highest {metric}</div>'
                f'<div class="big" style="color:{cat(top)[1]}">{fmt(top)}</div></div>',
                unsafe_allow_html=True)
    with st.container(height=520, border=True):
        st.markdown(f'<div class="label">{metric} by Station</div>' + ranked_rows(view, field),
                    unsafe_allow_html=True)
    st.markdown(f'<div class="panel"><div class="label">Last Updated (Pacific)</div>'
                f'<div style="color:#fff;font-size:1.15rem;font-weight:700">'
                f'{updated.strftime("%m/%d/%Y, %I:%M %p")}</div></div>', unsafe_allow_html=True)

# ---------------- CENTER bottom: count + info box (like "189 countries" + notes) ----------------
with center:
    c1, c2 = st.columns([1, 4.2])
    n = int(view[field].notna().sum())
    c1.markdown(f'<div class="panel" style="height:96px"><div class="big" style="color:#fff">{n}</div>'
                f'<div class="label">stations reporting</div></div>', unsafe_allow_html=True)
    if len(picked_row):
        pr = picked_row.iloc[0]
        st_hist = df[df["SiteName"] == pr.SiteName].dropna(subset=["OZONEPM_AQI"]).sort_values("ValidTime")
        cname, ccolor = cat(pr.OZONEPM_AQI)
        if len(st_hist):
            chg = st_hist["OZONEPM_AQI"].iloc[-1] - st_hist["OZONEPM_AQI"].iloc[0]
            pk = st_hist.loc[st_hist["OZONEPM_AQI"].idxmax()]
            chg_txt = (f'{"▲" if chg > 0 else "▼" if chg < 0 else "■"} {abs(int(chg))} vs 24 h ago · '
                       f'24-h peak {int(pk.OZONEPM_AQI)} at {pk.ValidTime.strftime("%I %p")}')
        else:
            chg_txt = "no readings in the last 24 h"
        c2.markdown(f'<div class="panel" style="height:96px;text-align:left"><div class="note">'
                    f'<b style="color:#fff;font-size:0.95rem">📍 {pr.SiteName}</b> &nbsp; '
                    f'<b style="color:{ccolor}">AQI {fmt(pr.OZONEPM_AQI)} · {cname}</b><br>'
                    f'PM2.5 AQI <b style="color:{cat(pr.PM25_AQI)[1]}">{fmt(pr.PM25_AQI)}</b> · '
                    f'Ozone AQI <b style="color:{cat(pr.OZONE_AQI)[1]}">{fmt(pr.OZONE_AQI)}</b> · '
                    f'{chg_txt} · last reading {pr.ValidTime.strftime("%I %p")}<br>'
                    f'<b style="color:{ccolor}">Advice:</b> {ADVICE[cname]}</div></div>',
                    unsafe_allow_html=True)
    else:
        worst_name = cat(view["OZONEPM_AQI"].max())[0]
        c2.markdown(f'<div class="panel" style="height:96px;text-align:left">'
                    f'<div class="note"><b style="color:{cat(view["OZONEPM_AQI"].max())[1]}">'
                    f'Health advice ({worst_name}):</b> {ADVICE[worst_name]}<br>'
                    f'Data: <a href="https://www.airnow.gov" target="_blank">EPA AirNow</a> (preliminary, not '
                    f'regulatory) via Esri Living Atlas. Click a circle, a bar, or search a station '
                    f'for its details.</div></div>', unsafe_allow_html=True)

# ---------------- RIGHT: two ranked lists + hourly bar chart ----------------
with right:
    r1, r2 = st.columns(2)

    # List 1: cleanest air now (lowest AQI first) - complements the "worst" list on the left
    with r1:
        clean = view.dropna(subset=["OZONEPM_AQI"]).sort_values("OZONEPM_AQI")
        good = int((clean["OZONEPM_AQI"] <= 50).sum())
        rows = "".join(
            f'<div class="row"><span style="color:{cat(r.OZONEPM_AQI)[1]};font-weight:700">'
            f'AQI {int(r.OZONEPM_AQI)}</span><br><span class="name">{r.SiteName}</span></div>'
            for r in clean.itertuples())
        with st.container(height=385, border=True):
            st.markdown(f'<div class="label">Cleanest air now</div>'
                        f'<div class="big" style="color:#00E400;font-size:2rem">{good}</div>'
                        f'<div class="label" style="margin-bottom:4px">stations with Good air · cleanest first</div>'
                        + (rows or '<div class="note">No stations in view.</div>'),
                        unsafe_allow_html=True)

    # List 2: biggest change over 24 h (newest reading minus oldest reading, per station)
    with r2:
        ts = (view_df.dropna(subset=["OZONEPM_AQI"]).sort_values("ValidTime")
                      .groupby("SiteName")["OZONEPM_AQI"].agg(["first", "last"]))
        ts["change"] = ts["last"] - ts["first"]
        ts = ts.reindex(ts["change"].abs().sort_values(ascending=False).index)
        worse = int((ts["change"] > 0).sum())
        rows = ""
        for name_, r in ts.iterrows():
            ch = r["change"]
            arrow, colr = ("▲", "#FF7E00") if ch > 0 else ("▼", "#00E400") if ch < 0 else ("■", "#bbb")
            rows += (f'<div class="row"><span style="color:{colr};font-weight:700">{arrow} {abs(int(ch))}</span>'
                     f' <span style="color:#aaa;font-size:0.8rem">now {int(r["last"])}</span>'
                     f'<br><span class="name">{name_}</span></div>')
        with st.container(height=385, border=True):
            st.markdown(f'<div class="label">Worse than 24 h ago</div>'
                        f'<div class="big" style="color:#FF7E00;font-size:2rem">{worse}</div>'
                        f'<div class="label" style="margin-bottom:4px">stations · biggest changes first</div>'
                        + (rows or '<div class="note">No stations in view.</div>'),
                        unsafe_allow_html=True)

    chart_src = df[df["SiteName"] == picked] if len(picked_row) else view_df
    hourly = chart_src.dropna(subset=["OZONEPM_AQI"]).copy()
    hourly["hour"] = hourly["ValidTime"].dt.floor("h").dt.tz_localize(None)
    # worst station in each hour (so the tooltip can say WHERE the peak was)
    trend = (hourly.loc[hourly.groupby("hour")["OZONEPM_AQI"].idxmax(),
                        ["hour", "OZONEPM_AQI", "SiteName"]]
                   .sort_values("hour").reset_index(drop=True))
    trend["Category"] = trend["OZONEPM_AQI"].apply(lambda a: cat(a)[0])
    with st.container(height=345, border=True):
        if len(trend):
            pk = trend.loc[trend["OZONEPM_AQI"].idxmax()]
            title = f"{picked} · AQI per hour" if len(picked_row) else "Highest AQI per hour"
            st.markdown(f'<div class="label" style="padding-bottom:10px">{title} · 24-h peak '
                        f'<b style="color:{cat(pk.OZONEPM_AQI)[1]}">{int(pk.OZONEPM_AQI)}</b> '
                        f'at {pk.hour.strftime("%I %p")}</div>', unsafe_allow_html=True)
            order = [c for _, c, _ in CATS]
            hover = alt.selection_point(on="mouseover", empty=True, clear="mouseout")
            pick = alt.selection_point(name="pick", on="click", fields=["SiteName"], empty=True)
            bars = alt.Chart(trend).mark_bar(width={"band": 0.8}).encode(
                x=alt.X("yearmonthdatehours(hour):T", title=None,
                        axis=alt.Axis(format="%I %p", labelColor="#ccc")),
                y=alt.Y("OZONEPM_AQI:Q", title=None, axis=alt.Axis(labelColor="#ccc")),
                color=alt.Color("Category:N", legend=None,
                                scale=alt.Scale(domain=order, range=[h for _, _, h in CATS])),
                opacity=alt.condition(hover, alt.value(1.0), alt.value(0.35)),
                tooltip=[alt.Tooltip("hour:T", title="Time", format="%a %b %d, %I %p"),
                         alt.Tooltip("OZONEPM_AQI:Q", title="Highest AQI"),
                         alt.Tooltip("Category:N", title="Category"),
                         alt.Tooltip("SiteName:N", title="Station")],
            ).add_params(hover, pick).properties(height=255).configure(background="transparent")
            st.altair_chart(bars, width="stretch", key=chart_key,
                            on_select="rerun", selection_mode="pick")
            st.markdown('<div class="note" style="text-align:center">Click a bar to fly the map to '
                        'that station · click empty space to clear</div>', unsafe_allow_html=True)
