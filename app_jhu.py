"""
California Air Quality - Johns Hopkins-style dashboard (Streamlit)
Dark theme, big numbers, ranked list (left), dark map with sized circles (center),
headline + trend charts (right).

Run:  python -m streamlit run app_jhu.py
"""
import altair as alt
import pandas as pd
import folium
import requests
import streamlit as st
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


def aqi_chart(series, height=260):
    """Line + dots over shaded EPA AQI bands (like the ArcGIS chart guides)."""
    data = series.dropna().reset_index()
    data.columns = ["time", "aqi"]
    data["time"] = data["time"].dt.tz_localize(None)        # show Pacific clock time
    ymin = max(0, float(data["aqi"].min()) - 10)
    ymax = max(60, float(data["aqi"].max()) + 10)
    bands = pd.DataFrame({"y0": [0, 50, 100, 150, 200, 300],
                          "y1": [50, 100, 150, 200, 300, 500],
                          "c": [h for _, _, h in CATS]})
    bands = bands[(bands.y1 > ymin) & (bands.y0 < ymax)].copy()
    bands["y0"] = bands["y0"].clip(lower=ymin)
    bands["y1"] = bands["y1"].clip(upper=ymax)
    y = alt.Scale(domain=[ymin, ymax], nice=False)

    bg = alt.Chart(bands).mark_rect(opacity=0.35).encode(
        y=alt.Y("y0:Q", scale=y, title="AQI"), y2="y1:Q",
        color=alt.Color("c:N", scale=None))
    line = alt.Chart(data).mark_line(
        color="#4FC3F7", strokeWidth=2,
        point=alt.OverlayMarkDef(color="#4FC3F7", filled=True, size=55),
    ).encode(
        x=alt.X("time:T", title="Time (Pacific)", axis=alt.Axis(format="%I %p")),
        y=alt.Y("aqi:Q", scale=y),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%b %d, %I:%M %p"),
                 alt.Tooltip("aqi:Q", title="AQI")],
    )
    return (bg + line).properties(height=height)



# ---------------------------------------------------------------
# PAGE STYLE (dark, JHU-like panels)
# ---------------------------------------------------------------
st.set_page_config(page_title="California Air Quality", layout="wide")
st.markdown("""
<style>
  .stApp {background:#1b1b1b;}
  .block-container {padding-top:3.5rem; padding-bottom:0;}  /* clear Streamlit's top bar */
  header[data-testid="stHeader"] {background:#1b1b1b;}
  .panel {background:#222; border:1px solid #333; padding:10px 14px; margin-bottom:10px;}
  .label {color:#bbb; font-size:0.85rem; text-align:center;}
  .big {font-size:2.6rem; font-weight:700; text-align:center; line-height:1.1;}
  .row {border-bottom:1px solid #333; padding:4px 0; font-size:0.9rem; color:#ddd;}
  .row b {display:inline-block; min-width:42px;}
  .head {background:#2b2b2b; color:#fff; padding:8px 14px; font-size:1.4rem;
         border:1px solid #333; margin-bottom:10px;}
  .note {color:#888; font-size:0.75rem;}
</style>
""", unsafe_allow_html=True)

df = load_data()
if df.empty:
    st.error("No data returned from AirNow. Try again later.")
    st.stop()

latest = (df.sort_values("ValidTime")
            .groupby("SiteName", as_index=False).tail(1)
            .reset_index(drop=True))
latest[["category", "hex"]] = latest["OZONEPM_AQI"].apply(lambda a: pd.Series(cat(a)))

updated = df["ValidTime"].max().strftime("%b %d, %Y %I:%M %p")
st.markdown(f'<div class="head">California Air Quality Dashboard '
            f'<span class="note">· EPA AirNow · last updated {updated} (Pacific)</span></div>',
            unsafe_allow_html=True)

left, center, right = st.columns([1.1, 3, 1.4])

# ---------------- CENTER first: the map decides what is "in view" ----------------
with center:
    # Esri Dark Gray Canvas: free, no API key needed
    m = folium.Map(
        location=[36.8, -119.4], zoom_start=6, control_scale=True,
        tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
               "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"),
        attr="Esri, HERE, Garmin, © OpenStreetMap contributors",
    )
    for r in latest.itertuples():
        aqi = r.OZONEPM_AQI
        folium.CircleMarker(
            location=[r.lat, r.lon],
            radius=4 if pd.isna(aqi) else max(4, min(aqi / 6, 30)),  # size by AQI
            color="#141414", weight=1,
            fill=True, fill_color=r.hex, fill_opacity=0.75,
            popup=folium.Popup(  # click a circle to see details
                f"<b>{r.SiteName}</b><br>AQI {'–' if pd.isna(aqi) else int(aqi)}"
                f"<br>{r.category}", max_width=220),
        ).add_to(m)
    out = st_folium(m, height=560, use_container_width=True,
                    key="map", returned_objects=["bounds"])

# Filter everything to the current map view (like ArcGIS "filter by map extent")
b = (out or {}).get("bounds")
if b and b.get("_southWest") and b.get("_northEast"):
    s, w = b["_southWest"]["lat"], b["_southWest"]["lng"]
    n_, e = b["_northEast"]["lat"], b["_northEast"]["lng"]
    in_view = latest["lat"].between(s, n_) & latest["lon"].between(w, e)
    view = latest[in_view]
    view_df = df[df["SiteName"].isin(view["SiteName"])]
else:  # first load, before the map reports its bounds
    view, view_df = latest, df


# Short health advice per category (summarized from EPA AQI guidance)
ADVICE = {
    "Good": "Air is clean. A good day to be active outside.",
    "Moderate": "Acceptable for most. Unusually sensitive people may want to ease off long or hard outdoor activity.",
    "Unhealthy for Sensitive Groups": "Children, older adults, and people with asthma, heart or lung disease should cut back on long or hard outdoor activity.",
    "Unhealthy": "Everyone should reduce long or hard outdoor activity; sensitive groups should avoid it.",
    "Very Unhealthy": "Everyone should avoid long or hard outdoor activity; sensitive groups stay indoors.",
    "Hazardous": "Everyone should avoid outdoor activity.",
    "No data": "No current readings in this area.",
}

with center:   # share of stations in each category (more meaningful than raw counts)
    counts = view["category"].value_counts()
    total = max(int(view["OZONEPM_AQI"].notna().sum()), 1)
    cols = st.columns(4)
    for col, (name, hexc) in zip(cols, [("Good", "#00E400"), ("Moderate", "#FFFF00"),
                                        ("Unhealthy for Sensitive Groups", "#FF7E00"),
                                        ("Unhealthy", "#FF0000")]):
        k = int(counts.get(name, 0))
        col.markdown(f'<div class="panel"><div class="label">{name}</div>'
                     f'<div class="big" style="color:{hexc};font-size:1.8rem">'
                     f'{round(100 * k / total)}%</div>'
                     f'<div class="label">{k} stations</div></div>', unsafe_allow_html=True)

ranked = view.dropna(subset=["OZONEPM_AQI"]).sort_values("OZONEPM_AQI", ascending=False)

# ---------------- LEFT: totals + ranked list ----------------
with left:
    n = int(view["OZONEPM_AQI"].notna().sum())
    st.markdown(f'<div class="panel"><div class="label">Stations reporting (in view)</div>'
                f'<div class="big" style="color:#fff">{n}</div></div>', unsafe_allow_html=True)
    rows = "".join(
        f'<div class="row"><b style="color:{r.hex}">{int(r.OZONEPM_AQI)}</b> {r.SiteName}</div>'
        for r in ranked.itertuples())
    st.markdown('<div class="label">Stations by AQI</div>', unsafe_allow_html=True)
    with st.container(height=520):
        st.markdown(rows or '<div class="note">No stations in view.</div>',
                    unsafe_allow_html=True)


# ---------------- RIGHT: headline, what changed, why, what to do ----------------
with right:
    top = view["OZONEPM_AQI"].max()
    name, hexc = cat(top)
    worst = ranked.iloc[0].SiteName if len(ranked) else "–"
    st.markdown(f'<div class="panel"><div class="label">Highest AQI in view</div>'
                f'<div class="big" style="color:{hexc}">{int(top) if pd.notna(top) else "–"}</div>'
                f'<div class="label">{name} · {worst}</div></div>', unsafe_allow_html=True)

    hourly = view_df.dropna(subset=["OZONEPM_AQI"]).copy()
    hourly["hour"] = hourly["ValidTime"].dt.floor("h")
    trend = hourly.groupby("hour").agg(max_aqi=("OZONEPM_AQI", "max"),
                                       pm25=("PM25_AQI", "max"),
                                       ozone=("OZONE_AQI", "max"))

    # 1) 24-hour peak  2) change vs ~24 h ago
    c1, c2 = st.columns(2)
    if len(trend):
        peak_t, peak_v = trend["max_aqi"].idxmax(), trend["max_aqi"].max()
        c1.markdown(f'<div class="panel"><div class="label">24-h peak</div>'
                    f'<div class="big" style="color:{cat(peak_v)[1]};font-size:1.8rem">{int(peak_v)}</div>'
                    f'<div class="label">{peak_t.strftime("%a %I %p")}</div></div>',
                    unsafe_allow_html=True)
        change = trend["max_aqi"].iloc[-1] - trend["max_aqi"].iloc[0]
        arrow, colr = ("▲", "#FF7E00") if change > 0 else ("▼", "#00E400") if change < 0 else ("■", "#bbb")
        c2.markdown(f'<div class="panel"><div class="label">Change since 24 h ago</div>'
                    f'<div class="big" style="color:{colr};font-size:1.8rem">{arrow} {abs(int(change))}</div>'
                    f'<div class="label">highest AQI</div></div>', unsafe_allow_html=True)

    # 3) Which pollutant is driving it  4) What residents should do
    pm, oz = view["PM25_AQI"].max(), view["OZONE_AQI"].max()
    driver = "PM2.5 (fine particles)" if (pd.notna(pm) and (pd.isna(oz) or pm >= oz)) else "Ozone (smog)"
    st.markdown(f'<div class="panel"><div class="label">Main pollutant</div>'
                f'<div style="text-align:center;font-size:1.3rem;font-weight:700;color:#fff">{driver}</div>'
                f'<div class="label">PM2.5 AQI {int(pm) if pd.notna(pm) else "–"} · '
                f'Ozone AQI {int(oz) if pd.notna(oz) else "–"}</div>'
                f'<div class="label" style="margin-top:8px;color:{hexc}">{ADVICE[name]}</div></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="label">Highest AQI · last 24 hours</div>', unsafe_allow_html=True)
    st.altair_chart(aqi_chart(trend["max_aqi"], height=300), width="stretch")

# ---------------- BOTTOM ROW: donut + PM2.5 vs Ozone ----------------
st.markdown("<br>", unsafe_allow_html=True)
b1, b2 = st.columns([1.2, 2.8])

with b1:
    st.markdown('<div class="label">Share of stations by AQI category</div>', unsafe_allow_html=True)
    order = [n for _, n, _ in CATS]
    shares = (view.dropna(subset=["OZONEPM_AQI"])["category"]
                  .value_counts().reindex(order).dropna().reset_index())
    shares.columns = ["Category", "Stations"]
    shares["Percent"] = (100 * shares["Stations"] / shares["Stations"].sum()).round(0)
    donut = alt.Chart(shares).mark_arc(innerRadius=70, stroke="#1b1b1b", strokeWidth=2).encode(
        theta=alt.Theta("Stations:Q"),
        color=alt.Color("Category:N",
                        scale=alt.Scale(domain=order, range=[h for _, _, h in CATS]),
                        legend=alt.Legend(orient="bottom", columns=2, title=None)),
        order=alt.Order("Stations:Q", sort="descending"),
        tooltip=["Category", "Stations", alt.Tooltip("Percent:Q", format=".0f", title="%")],
    ).properties(height=320)
    st.altair_chart(donut, width="stretch")

with b2:
    st.markdown('<div class="label">PM2.5 vs Ozone · highest AQI per hour (in view)</div>',
                unsafe_allow_html=True)
    long = (trend[["pm25", "ozone"]]
              .rename(columns={"pm25": "PM2.5", "ozone": "Ozone"})
              .reset_index().melt("hour", var_name="Pollutant", value_name="AQI").dropna())
    long["hour"] = long["hour"].dt.tz_localize(None)
    poll = alt.Chart(long).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=45, filled=True)).encode(
        x=alt.X("hour:T", title="Time (Pacific)", axis=alt.Axis(format="%I %p")),
        y=alt.Y("AQI:Q", title="AQI"),
        color=alt.Color("Pollutant:N", scale=alt.Scale(domain=["PM2.5", "Ozone"],
                                                       range=["#FF4B4B", "#4FC3F7"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("hour:T", title="Time", format="%b %d, %I %p"), "Pollutant", "AQI"],
    ).properties(height=340)
    st.altair_chart(poll, width="stretch")

st.markdown('<div class="note">AirNow data are preliminary and not fully verified. '
            'Circle size and color = Ozone & PM AQI (EPA categories). '
            'Cards, list and charts follow the map view.</div>',
            unsafe_allow_html=True)
