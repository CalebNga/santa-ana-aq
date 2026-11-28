"""
Santa Ana Air Quality - open-source dashboard (Streamlit)
Same idea as the ArcGIS dashboard: map + cards + ranked list + 24-hour trend.

Run:  streamlit run app.py
"""
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

# ---------------------------------------------------------------
# 1. DATA  (same EPA AirNow "last 24 hours" layer you used in ArcGIS)
# ---------------------------------------------------------------
URL = ("https://services.arcgis.com/cJ9YHowT8TU7DUyn/ArcGIS/rest/services/"
       "Air_Now_Monitor_Data_Public/FeatureServer/0/query")

# Box around Orange County / Santa Ana: xmin, ymin, xmax, ymax (lon/lat)
BBOX = "-118.20,33.40,-117.40,34.05"


@st.cache_data(ttl=3600)  # re-download at most once per hour (like "refresh interval")
def load_data() -> pd.DataFrame:
    params = {
        "where": "1=1",
        "geometry": BBOX,
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "outSR": 4326,
        "f": "json",
    }
    r = requests.get(URL, params=params, timeout=30)
    r.raise_for_status()
    rows = []
    for feat in r.json().get("features", []):
        attrs = feat["attributes"]
        geom = feat.get("geometry") or {}
        attrs["lon"], attrs["lat"] = geom.get("x"), geom.get("y")
        rows.append(attrs)
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # ValidTime comes as epoch milliseconds in UTC -> convert to local time
    df["ValidTime"] = (pd.to_datetime(df["ValidTime"], unit="ms", utc=True)
                         .dt.tz_convert("America/Los_Angeles"))

    # Negative or missing AQI = "no data" (the ND circles)
    for col in ["OZONEPM_AQI", "PM25_AQI", "OZONE_AQI"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col] < 0, col] = pd.NA
    df["SiteName"] = df["SiteName"].fillna("").replace("", "Unnamed station")
    return df


# ---------------------------------------------------------------
# 2. AQI CATEGORIES  (same EPA colors as the Arcade script)
# ---------------------------------------------------------------
CATEGORIES = [  # (upper limit, name, RGB)
    (50,  "Good",                           (0, 228, 0)),
    (100, "Moderate",                       (255, 255, 0)),
    (150, "Unhealthy for Sensitive Groups", (255, 126, 0)),
    (200, "Unhealthy",                      (255, 0, 0)),
    (300, "Very Unhealthy",                 (143, 63, 151)),
    (9999, "Hazardous",                     (126, 0, 35)),
]


def category(aqi):
    if pd.isna(aqi):
        return "No data", (189, 189, 189)
    for limit, name, rgb in CATEGORIES:
        if aqi <= limit:
            return name, rgb


# ---------------------------------------------------------------
# 3. LAYOUT
# ---------------------------------------------------------------
st.set_page_config(page_title="Santa Ana Air Quality", layout="wide")
st.title("Santa Ana Air Quality")
st.caption("Live EPA AirNow data · updated hourly · preliminary, not regulatory")

df = load_data()
if df.empty:
    st.error("No data returned from AirNow. Try again later.")
    st.stop()

# Latest reading per station (like the "Current" layer)
latest = (df.sort_values("ValidTime")
            .groupby("SiteName", as_index=False).tail(1)
            .reset_index(drop=True))
latest[["category", "color"]] = latest["OZONEPM_AQI"].apply(
    lambda a: pd.Series(category(a)))

# ---- Cards (indicators) ----
c1, c2, c3, c4 = st.columns(4)
top = latest["OZONEPM_AQI"].max()
c1.metric("Highest AQI", "–" if pd.isna(top) else int(top), category(top)[0])
c2.metric("PM2.5 AQI (max)", "–" if pd.isna(latest["PM25_AQI"].max())
          else int(latest["PM25_AQI"].max()))
c3.metric("Ozone AQI (max)", "–" if pd.isna(latest["OZONE_AQI"].max())
          else int(latest["OZONE_AQI"].max()))
c4.metric("Stations reporting", int(latest["OZONEPM_AQI"].notna().sum()))

# ---- Map + ranked list side by side ----
left, right = st.columns([3, 2])

with left:
    st.subheader("Monitoring stations")
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=latest,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius=1500,
        pickable=True,
        stroked=True,
        get_line_color=[0, 0, 0],
        line_width_min_pixels=1,
    )
    view = pdk.ViewState(latitude=33.75, longitude=-117.87, zoom=9)  # Santa Ana
    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        map_style="light",
        tooltip={"text": "{SiteName}\nAQI: {OZONEPM_AQI} ({category})"},
    ))

with right:
    st.subheader("Stations ranked (worst first)")
    ranked = (latest[["SiteName", "OZONEPM_AQI", "category"]]
              .sort_values("OZONEPM_AQI", ascending=False)
              .rename(columns={"SiteName": "Station",
                               "OZONEPM_AQI": "AQI",
                               "category": "Category"}))
    st.dataframe(ranked, hide_index=True, use_container_width=True)

# ---- 24-hour trend for a selected station (list -> chart action) ----
st.subheader("24-hour trend")
station = st.selectbox("Choose a station", sorted(latest["SiteName"].unique()))
trend = (df[df["SiteName"] == station]
         .sort_values("ValidTime")
         .set_index("ValidTime")[["OZONEPM_AQI", "PM25_AQI", "OZONE_AQI"]]
         .rename(columns={"OZONEPM_AQI": "Overall AQI",
                          "PM25_AQI": "PM2.5 AQI",
                          "OZONE_AQI": "Ozone AQI"}))
st.line_chart(trend)
st.caption("AQI 0–50 Good · 51–100 Moderate · 101–150 Unhealthy for Sensitive Groups")
