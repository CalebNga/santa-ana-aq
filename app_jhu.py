"""
Air Quality RASTER dashboard (Streamlit) - Santa Ana OR the entire United States
--------------------------------------------------------------------------------
Turns live EPA AirNow station readings into a continuous raster surface with
inverse-distance weighting (IDW, k nearest stations per cell).

  * Region switch: Santa Ana (~500 m cells) or United States (~20 km cells)
  * Controls: pollutant, hour (last 24 h), opacity, EPA / stretched colors, stations on/off
  * Click anywhere -> estimated value at that spot + nearest measuring stations
  * Area summary: focus value, area max / mean, % of area in each AQI category, hourly chart

No API keys needed. Run locally:  python -m streamlit run app_raster.py
"""
import altair as alt
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.spatial import cKDTree
from streamlit_folium import st_folium

URL = ("https://services.arcgis.com/cJ9YHowT8TU7DUyn/ArcGIS/rest/services/"
       "Air_Now_Monitor_Data_Public/FeatureServer/0/query")
FIELDS = {"Overall AQI": "OZONEPM_AQI", "PM2.5 AQI": "PM25_AQI", "Ozone AQI": "OZONE_AQI"}

# ===============================================================
# 1. REGIONS (area of interest, grid size, how far to trust a station)
# ===============================================================
REGIONS = {
    "Santa Ana": dict(
        focus=("Santa Ana", 33.7455, -117.8677), zoom=11, min_zoom=10,
        aoi={"w": -118.15, "s": 33.50, "e": -117.55, "n": 33.98},
        fetch={"w": -118.45, "s": 33.30, "e": -117.20, "n": 34.20},
        cell=0.005, max_km=15, k=8, dot=5),
    "United States": dict(
        focus=("Santa Ana", 33.7455, -117.8677), zoom=4, min_zoom=3,
        aoi={"w": -125.0, "s": 24.5, "e": -66.5, "n": 49.5},
        fetch={"w": -125.0, "s": 24.5, "e": -66.5, "n": 49.5},
        cell=0.2, max_km=150, k=8, dot=2.5),
}


# ===============================================================
# 2. DATA (cached per region for 30 minutes)
# ===============================================================
@st.cache_data(ttl=1800, show_spinner="Downloading EPA AirNow data…")
def load_data(w, s, e, n) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        params = {"where": "1=1", "geometry": f"{w},{s},{e},{n}",
                  "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                  "spatialRel": "esriSpatialRelIntersects",
                  "outFields": "SiteName,OZONEPM_AQI,PM25_AQI,OZONE_AQI,ValidTime",
                  "outSR": 4326, "f": "json", "resultOffset": offset, "resultRecordCount": 2000}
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
    df = df.dropna(subset=["lat", "lon"])
    df["ValidTime"] = (pd.to_datetime(df["ValidTime"], unit="ms", utc=True)
                         .dt.tz_convert("America/Los_Angeles"))
    df["hour"] = df["ValidTime"].dt.floor("h")
    for c in FIELDS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan
    df["SiteName"] = df["SiteName"].fillna("").replace("", "Unnamed station")
    return df


# ===============================================================
# 3. RASTER MATH: k-nearest IDW on a lat/lon grid (fast for 1000s of stations)
# ===============================================================
EARTH_KM = 6371.0


def xyz(lat, lon):
    """lat/lon (deg) -> 3-D unit-sphere coordinates, so KD-tree distances work anywhere."""
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def idw(pts, col, qlat, qlon, k, max_km, power=2.0):
    """IDW values at query points (arrays). NaN where the nearest station is > max_km away."""
    p = pts.dropna(subset=[col])
    qlat, qlon = np.atleast_1d(qlat), np.atleast_1d(qlon)
    if p.empty:
        return np.full(qlat.shape, np.nan)
    k = min(k, len(p))
    tree = cKDTree(xyz(p["lat"].values, p["lon"].values))
    d, i = tree.query(xyz(qlat.ravel(), qlon.ravel()), k=k)
    d, i = d.reshape(len(d), -1), i.reshape(len(i), -1)
    d_km = 2 * EARTH_KM * np.arcsin(np.clip(d / 2, 0, 1))      # chord -> great-circle km
    w = 1.0 / np.maximum(d_km, 0.5) ** power
    vals = p[col].values[i]
    out = (w * vals).sum(1) / w.sum(1)
    out[d_km[:, 0] > max_km] = np.nan
    return out.reshape(qlat.shape)


def nearest_km(pts, lat, lon, n=3):
    p = pts.copy()
    d, _ = cKDTree(xyz([lat], [lon])).query(xyz(p["lat"].values, p["lon"].values))
    p["km"] = 2 * EARTH_KM * np.arcsin(np.clip(d / 2, 0, 1))
    return p.nsmallest(n, "km")


# ===============================================================
# 4. COLORS, CATEGORIES, ADVICE
# ===============================================================
BREAKS = np.array([0, 25, 50, 75, 100, 125, 150, 200, 300, 500])
RGB = np.array([[0, 104, 55], [26, 152, 80], [0, 228, 0], [200, 240, 0], [255, 255, 0],
                [255, 190, 0], [255, 126, 0], [255, 0, 0], [143, 63, 151], [126, 0, 35]])
S_BREAKS = np.array([0.0, 0.33, 0.66, 1.0])
S_RGB = np.array([[49, 54, 149], [33, 184, 160], [255, 230, 60], [215, 48, 39]])
CATS = [(50, "Good", "#00E400"), (100, "Moderate", "#FFFF00"),
        (150, "Unhealthy for Sensitive Groups", "#FF7E00"), (200, "Unhealthy", "#FF0000"),
        (300, "Very Unhealthy", "#8F3F97"), (9999, "Hazardous", "#7E0023")]
ADVICE = {
    "Good": "Air is clean. A good day to be active outside.",
    "Moderate": "Acceptable for most people. Unusually sensitive people may want to ease off long or hard outdoor activity.",
    "Unhealthy for Sensitive Groups": "Children, older adults, and people with asthma, heart or lung disease should cut back on long or hard outdoor activity.",
    "Unhealthy": "Everyone should reduce long or hard outdoor activity; sensitive groups should avoid it.",
    "Very Unhealthy": "Everyone should avoid long or hard outdoor activity.",
    "Hazardous": "Everyone should avoid outdoor activity.",
    "No data": "No readings available.",
}


def cat(v):
    if v is None or pd.isna(v):
        return "No data", "#777777"
    for lim, name, h in CATS:
        if v <= lim:
            return name, h


def to_rgba(grid, alpha, stretch=False):
    img = np.zeros(grid.shape + (4,), dtype=np.uint8)
    if stretch:
        lo, hi = np.nanmin(grid), np.nanmax(grid)
        v, breaks, rgb = (grid - lo) / max(hi - lo, 1e-6), S_BREAKS, S_RGB
    else:
        v, breaks, rgb = np.clip(grid, 0, 500), BREAKS, RGB
    for k in range(3):
        img[..., k] = np.interp(np.nan_to_num(v), breaks, rgb[:, k])
    img[..., 3] = np.where(np.isnan(grid), 0, int(alpha * 255))
    return img


def fmt(v):
    return "–" if v is None or pd.isna(v) else f"{int(round(v))}"


# ===============================================================
# 5. PAGE
# ===============================================================
st.set_page_config(page_title="Air Quality · Raster", page_icon="🗺️", layout="wide")
st.markdown("""
<style>
  .stApp {background:#000;}
  header[data-testid="stHeader"] {background:#000;}
  .block-container {padding:2.6rem 0.8rem 0 0.8rem; max-width:100%;}
  div[data-testid="stHorizontalBlock"] {gap:0.4rem;}
  div[data-testid="stVerticalBlock"] {gap:0.4rem;}
  .panel {background:#1c1c1c; border:1px solid #3a3a3a; padding:6px 10px; text-align:center;}
  .label {color:#ddd; font-size:0.85rem;}
  .small {color:#aaa; font-size:0.76rem;}
  .big {font-size:2.1rem; font-weight:700; line-height:1.1;}
  .hero {font-size:3.8rem; font-weight:800; line-height:1;}
  .head {background:#1c1c1c; border:1px solid #3a3a3a; color:#fff; padding:3px 12px; font-size:1.25rem;}
  .head span {color:#aaa; font-size:0.8rem;}
  .bar {display:flex; align-items:center; gap:6px; font-size:0.78rem; color:#ddd; margin:3px 0; text-align:left;}
  .bar .track {flex:1; background:#2a2a2a; height:12px;}
  .legend {height:12px; border:1px solid #3a3a3a;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background:#1c1c1c; border-color:#3a3a3a !important;
         border-radius:0 !important;}
</style>
""", unsafe_allow_html=True)

# ---------------- header: title + region switch ----------------
hd1, hd2 = st.columns([3.3, 1])
region = hd2.radio("Region", list(REGIONS), horizontal=True, label_visibility="collapsed",
                   key="region")
R = REGIONS[region]
AOI = R["aoi"]
hd1.markdown(f'<div class="head">Air Quality · Raster view · {region} '
             f'<span>&nbsp;IDW surface from live EPA AirNow stations · cells ≈ '
             f'{"500 m" if R["cell"] < 0.01 else "20 km"}</span></div>', unsafe_allow_html=True)

if st.session_state.get("last_region") != region:          # new region: forget old click
    st.session_state["clicked"] = None
    st.session_state["last_region"] = region

df = load_data(**R["fetch"])
if df.empty:
    st.error("No data returned from EPA AirNow. Please try again later.")
    st.stop()

lons = np.arange(AOI["w"] + R["cell"] / 2, AOI["e"], R["cell"])
lats = np.arange(AOI["n"] - R["cell"] / 2, AOI["s"], -R["cell"])     # north -> south
GLON, GLAT = np.meshgrid(lons, lats)
hours = sorted(df["hour"].dropna().unique())
fname, flat, flon = R["focus"]

left, center, right = st.columns([1.1, 2.9, 1.45])

# ---------------- controls under the map ----------------
with center:
    map_slot = st.container()
    c1, c2, c3, c4, c5 = st.columns([1.5, 1.9, 0.8, 0.85, 0.6])
    metric = c1.radio("Pollutant", list(FIELDS), horizontal=True, label_visibility="collapsed")
    field = FIELDS[metric]
    hour = pd.Timestamp(c2.select_slider(
        "Hour", options=[pd.Timestamp(h).isoformat() for h in hours],
        value=pd.Timestamp(hours[-1]).isoformat(),
        format_func=lambda h: pd.Timestamp(h).strftime("%a %I %p"), label_visibility="collapsed"))
    alpha = c3.slider("Opacity", 0.2, 0.9, 0.65, 0.05, label_visibility="collapsed")
    stretch = c4.radio("Colors", ["EPA", "Stretch"], horizontal=True, label_visibility="collapsed",
                       help="EPA = official AQI colors. Stretch = colors spread over the current "
                            "lowest to highest value.") == "Stretch"
    show_pts = c5.toggle("Stations", value=(region == "Santa Ana"))

pts = (df[df["hour"] == hour].sort_values("ValidTime")
         .groupby("SiteName", as_index=False).tail(1))
grid = idw(pts, field, GLAT, GLON, R["k"], R["max_km"])
valid = grid[~np.isnan(grid)]

# ---------------- map ----------------
with map_slot:
    m = folium.Map(location=[(AOI["s"] + AOI["n"]) / 2 if region != "Santa Ana" else flat,
                             (AOI["w"] + AOI["e"]) / 2 if region != "Santa Ana" else flon],
                   zoom_start=R["zoom"], min_zoom=R["min_zoom"], max_zoom=15,
                   max_bounds=True, min_lat=AOI["s"] - 3, max_lat=AOI["n"] + 3,
                   min_lon=AOI["w"] - 5, max_lon=AOI["e"] + 5, control_scale=True,
                   tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                          "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"),
                   attr="Esri, HERE, Garmin, © OpenStreetMap contributors")
    if valid.size:
        folium.raster_layers.ImageOverlay(
            image=to_rgba(grid, alpha, stretch),
            bounds=[[AOI["s"], AOI["w"]], [AOI["n"], AOI["e"]]],
            mercator_project=True, interactive=False, zindex=1).add_to(m)
    if show_pts:
        for r in pts.itertuples():
            v = getattr(r, field)
            folium.CircleMarker([r.lat, r.lon], radius=R["dot"], color="#000", weight=1,
                                fill=True, fill_color=cat(v)[1], fill_opacity=1,
                                tooltip=f"{r.SiteName}: {fmt(v)}").add_to(m)
    folium.Marker([flat, flon], tooltip=fname,
                  icon=folium.DivIcon(html='<div style="color:#4FC3F7;font-size:20px;'
                                           'text-shadow:0 0 4px #000;transform:translate(-8px,-14px)">★</div>')
                  ).add_to(m)
    clicked = st.session_state.get("clicked")
    if clicked:
        folium.CircleMarker(clicked, radius=8, color="#fff", weight=3, fill=False).add_to(m)
    out = st_folium(m, height=530, use_container_width=True, key=f"rmap_{region}",
                    returned_objects=["last_clicked"])

lc = (out or {}).get("last_clicked")
if lc and [lc["lat"], lc["lng"]] != st.session_state.get("clicked"):
    st.session_state["clicked"] = [lc["lat"], lc["lng"]]
    st.rerun()

with center:   # legend matching the color mode
    if stretch and valid.size:
        st.markdown('<div class="legend" style="background:linear-gradient(90deg,'
                    'rgb(49,54,149),rgb(33,184,160),rgb(255,230,60),rgb(215,48,39))"></div>'
                    f'<div class="small" style="display:flex;justify-content:space-between">'
                    f'<span>{valid.min():.0f} (lowest now)</span><span>Stretched · {metric}</span>'
                    f'<span>{valid.max():.0f} (highest now)</span></div>', unsafe_allow_html=True)
    else:
        grad = ",".join(f"rgb({r},{g},{b}) {100 * x / 300:.0f}%" for x, (r, g, b) in
                        zip(BREAKS[BREAKS <= 300], RGB[BREAKS <= 300]))
        st.markdown(f'<div class="legend" style="background:linear-gradient(90deg,{grad})"></div>'
                    '<div class="small" style="display:flex;justify-content:space-between">'
                    '<span>0 Good</span><span>51 Moderate</span><span>101 USG</span>'
                    '<span>151 Unhealthy</span><span>201 Very Unhealthy</span><span>300+</span></div>',
                    unsafe_allow_html=True)

# ---------------- LEFT: headline + area summary ----------------
with left:
    if region == "Santa Ana":
        v = idw(pts, field, flat, flon, R["k"], R["max_km"])[0]
        title, where = f"Santa Ana · {metric}", ""
    else:   # national view: the worst cell right now, and the station behind it
        if valid.size:
            iy, ix = np.unravel_index(np.nanargmax(grid), grid.shape)
            v = grid[iy, ix]
            st_near = nearest_km(pts.dropna(subset=[field]), lats[iy], lons[ix], 1)
            where = f"near {st_near.iloc[0].SiteName}" if len(st_near) else ""
        else:
            v, where = np.nan, ""
        title = f"Worst air in the US · {metric}"
    n, c = cat(v)
    st.markdown(f'<div class="panel" style="border-top:4px solid {c}">'
                f'<div class="label">{title}</div>'
                f'<div class="hero" style="color:{c}">{fmt(v)}</div>'
                f'<div style="color:{c};font-weight:700">{n}</div>'
                f'<div class="small">{where}</div>'
                f'<div style="color:#eee;font-size:0.84rem;margin:6px 0">{ADVICE[n]}</div>'
                f'<div class="small">{hour.strftime("%a %b %d, %I %p")} (Pacific) · '
                f'{int(pts[field].notna().sum())} stations</div></div>', unsafe_allow_html=True)

    a1, a2 = st.columns(2)
    for col, label, val in [(a1, "Area max", valid.max() if valid.size else np.nan),
                            (a2, "Area mean", valid.mean() if valid.size else np.nan)]:
        col.markdown(f'<div class="panel"><div class="label">{label}</div>'
                     f'<div class="big" style="color:{cat(val)[1]}">{fmt(val)}</div></div>',
                     unsafe_allow_html=True)

    bars = ""
    if valid.size:
        lo = 0
        for lim, name, h in CATS:
            share = 100 * ((valid > lo) & (valid <= lim)).mean() if lo else 100 * (valid <= lim).mean()
            lo = lim
            if share >= 0.5:
                label = "Unhealthy (SG)" if name.startswith("Unhealthy for") else name
                bars += (f'<div class="bar"><span style="width:92px">{label}</span>'
                         f'<div class="track"><div style="width:{share:.0f}%;background:{h};height:12px">'
                         f'</div></div><span style="width:34px;text-align:right">{share:.0f}%</span></div>')
    with st.container(height=170, border=True):
        st.markdown('<div class="label" style="text-align:center">Share of mapped area by AQI category</div>'
                    + (bars or '<div class="small">No data</div>'), unsafe_allow_html=True)

# ---------------- RIGHT: clicked point + hourly chart ----------------
with right:
    clicked = st.session_state.get("clicked")
    if clicked:
        v = idw(pts, field, clicked[0], clicked[1], R["k"], R["max_km"])[0]
        n, c = cat(v)
        near = nearest_km(pts.dropna(subset=[field]), clicked[0], clicked[1], 3)
        rows = "".join(f'<div class="small" style="text-align:left">• {r.SiteName}: '
                       f'<b style="color:{cat(getattr(r, field))[1]}">{fmt(getattr(r, field))}</b> '
                       f'({r.km:.0f} km)</div>' for r in near.itertuples())
        body = (f'<div class="label">Clicked point · {metric}</div>'
                f'<div class="big" style="color:{c}">{fmt(v)}</div>'
                f'<div style="color:{c};font-weight:700;font-size:0.9rem">{n}</div>'
                f'<div class="small">{clicked[0]:.3f}, {clicked[1]:.3f} · estimated'
                f'{" (too far from any station)" if pd.isna(v) else ""}</div>'
                f'<div class="label" style="margin-top:6px;text-align:left">Nearest stations (measured)</div>{rows}')
    else:
        body = ('<div class="label">Click anywhere on the map</div>'
                '<div class="small" style="margin-top:6px">to see the estimated value at that spot '
                'and the nearest measuring stations.</div>')
    st.markdown(f'<div class="panel" style="min-height:190px">{body}</div>', unsafe_allow_html=True)

    # hourly chart: Santa Ana estimate (local) or highest station value (US)
    recs = []
    for h in hours:
        ph = df[df["hour"] == h].sort_values("ValidTime").groupby("SiteName", as_index=False).tail(1)
        if region == "Santa Ana":
            val = idw(ph, field, flat, flon, R["k"], R["max_km"])[0]
        else:
            val = ph[field].quantile(0.95) if ph[field].notna().any() else np.nan
        recs.append({"hour": pd.Timestamp(h).tz_localize(None), "aqi": val,
                     "sel": pd.Timestamp(h) == hour})
    series = pd.DataFrame(recs).dropna()
    series["Category"] = series["aqi"].apply(lambda a: cat(a)[0])
    ctitle = (f"Santa Ana {metric} per hour" if region == "Santa Ana"
              else f"US {metric} per hour · 95th percentile of stations")
    with st.container(height=330, border=True):
        st.markdown(f'<div class="label" style="text-align:center;padding-bottom:6px">{ctitle} · '
                    f'selected hour outlined</div>', unsafe_allow_html=True)
        if len(series):
            chart = alt.Chart(series).mark_bar(width={"band": 0.8}).encode(
                x=alt.X("yearmonthdatehours(hour):T", title=None,
                        axis=alt.Axis(format="%I %p", labelColor="#ccc")),
                y=alt.Y("aqi:Q", title=None, axis=alt.Axis(labelColor="#ccc")),
                color=alt.Color("Category:N", legend=None,
                                scale=alt.Scale(domain=[n for _, n, _ in CATS], range=[h for _, _, h in CATS])),
                stroke=alt.condition("datum.sel", alt.value("#ffffff"), alt.value(None)),
                strokeWidth=alt.condition("datum.sel", alt.value(2.5), alt.value(0)),
                tooltip=[alt.Tooltip("hour:T", title="Time", format="%a %I %p"),
                         alt.Tooltip("aqi:Q", title="AQI", format=".0f"), "Category"],
            ).properties(height=260).configure(background="transparent")
            st.altair_chart(chart, width="stretch")

    st.markdown(f'<div class="panel small" style="text-align:left">Surface = IDW estimate from the '
                f'{R["k"]} nearest monitors, shown only within {R["max_km"]} km of a station. Dots are '
                f'measured values. Data: EPA AirNow (preliminary, not regulatory).</div>',
                unsafe_allow_html=True)
