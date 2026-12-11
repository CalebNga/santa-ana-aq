"""
Santa Ana Air Quality - RASTER dashboard (Streamlit)
-----------------------------------------------------
Turns live EPA AirNow station readings into a continuous raster surface (~500 m cells)
over Santa Ana / Orange County using inverse-distance weighting (IDW).

  * Map: color raster (EPA AQI colors) + stations on top, locked to the area of interest
  * Controls: pollutant, hour of day (last 24 h), raster opacity
  * Click anywhere on the map -> estimated AQI at that exact spot + nearest stations
  * Area summary: Santa Ana value, area max / mean, % of area in each AQI category
  * Chart: Santa Ana estimate per hour (selected hour highlighted)

No API keys needed. Run locally:  python -m streamlit run app_raster.py
"""
import altair as alt
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

# ===============================================================
# 1. AREA OF INTEREST + GRID
# ===============================================================
SA_LAT, SA_LON = 33.7455, -117.8677                          # Santa Ana
AOI = {"w": -118.15, "s": 33.50, "e": -117.55, "n": 33.98}   # raster extent
CELL = 0.005                                                 # degrees (~500 m)
FETCH = {"w": -118.45, "s": 33.30, "e": -117.20, "n": 34.20} # wider box: stations near the edges
URL = ("https://services.arcgis.com/cJ9YHowT8TU7DUyn/ArcGIS/rest/services/"
       "Air_Now_Monitor_Data_Public/FeatureServer/0/query")
FIELDS = {"Overall AQI": "OZONEPM_AQI", "PM2.5 AQI": "PM25_AQI", "Ozone AQI": "OZONE_AQI"}

LONS = np.arange(AOI["w"] + CELL / 2, AOI["e"], CELL)        # cell centers
LATS = np.arange(AOI["n"] - CELL / 2, AOI["s"], -CELL)       # north -> south (image row order)
GLON, GLAT = np.meshgrid(LONS, LATS)


# ===============================================================
# 2. DATA
# ===============================================================
@st.cache_data(ttl=1800)
def load_data() -> pd.DataFrame:
    rows, offset = [], 0
    bbox = f"{FETCH['w']},{FETCH['s']},{FETCH['e']},{FETCH['n']}"
    while True:
        params = {"where": "1=1", "geometry": bbox, "geometryType": "esriGeometryEnvelope",
                  "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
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
    df["ValidTime"] = (pd.to_datetime(df["ValidTime"], unit="ms", utc=True)
                         .dt.tz_convert("America/Los_Angeles"))
    df["hour"] = df["ValidTime"].dt.floor("h")
    for c in FIELDS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan
    df["SiteName"] = df["SiteName"].fillna("").replace("", "Unnamed station")
    return df


# ===============================================================
# 3. RASTER: IDW interpolation on the grid
# ===============================================================
def km_between(lat1, lon1, lat2, lon2):
    """Approximate distance in km (good enough at city scale)."""
    dy = (lat1 - lat2) * 111.0
    dx = (lon1 - lon2) * 111.0 * np.cos(np.radians(SA_LAT))
    return np.sqrt(dx ** 2 + dy ** 2)


MAX_KM = 15   # cells farther than this from every station are left empty (no guessing)


def idw_grid(pts: pd.DataFrame, col: str, power: float = 2.0) -> np.ndarray:
    """Return a 2-D array (rows = LATS, cols = LONS) of IDW-interpolated values."""
    p = pts.dropna(subset=[col])
    if p.empty:
        return np.full(GLAT.shape, np.nan)
    d = km_between(GLAT[..., None], GLON[..., None], p["lat"].values, p["lon"].values)
    w = 1.0 / np.maximum(d, 0.5) ** power
    g = (w * p[col].values).sum(-1) / w.sum(-1)
    g[d.min(-1) > MAX_KM] = np.nan
    return g


def idw_point(pts: pd.DataFrame, col: str, lat: float, lon: float, power: float = 2.0):
    p = pts.dropna(subset=[col])
    if p.empty:
        return np.nan
    d = km_between(lat, lon, p["lat"].values, p["lon"].values)
    w = 1.0 / np.maximum(d, 0.5) ** power
    return float((w * p[col].values).sum() / w.sum())


# EPA AQI colors, blended smoothly between breakpoints
# EPA ramp with shading INSIDE categories (dark green = cleanest), so clean days still show patterns
BREAKS = np.array([0, 25, 50, 75, 100, 125, 150, 200, 300, 500])
RGB = np.array([[0, 104, 55], [26, 152, 80], [0, 228, 0], [200, 240, 0], [255, 255, 0],
                [255, 190, 0], [255, 126, 0], [255, 0, 0], [143, 63, 151], [126, 0, 35]])
# "Stretched" ramp: blue -> teal -> yellow -> red over TODAY's min..max (shows small differences)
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


def to_rgba(grid: np.ndarray, alpha: float, stretch: bool = False) -> np.ndarray:
    """Values -> RGBA image (uint8). EPA ramp, or stretched to the current min..max."""
    img = np.zeros(grid.shape + (4,), dtype=np.uint8)
    if stretch:
        lo, hi = np.nanmin(grid), np.nanmax(grid)
        v = (grid - lo) / max(hi - lo, 1e-6)
        breaks, rgb = S_BREAKS, S_RGB
    else:
        v, breaks, rgb = np.clip(grid, 0, 500), BREAKS, RGB
    for k in range(3):
        img[..., k] = np.interp(np.nan_to_num(v), breaks, rgb[:, k])
    img[..., 3] = np.where(np.isnan(grid), 0, int(alpha * 255))
    return img


def fmt(v):
    return "–" if v is None or pd.isna(v) else f"{int(round(v))}"


# ===============================================================
# 4. PAGE
# ===============================================================
st.set_page_config(page_title="Santa Ana Air Quality · Raster", page_icon="🗺️", layout="wide")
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
  .hero {font-size:4rem; font-weight:800; line-height:1;}
  .head {background:#1c1c1c; border:1px solid #3a3a3a; color:#fff; padding:3px 12px; font-size:1.25rem;}
  .head span {color:#aaa; font-size:0.8rem;}
  .bar {display:flex; align-items:center; gap:6px; font-size:0.78rem; color:#ddd; margin:3px 0; text-align:left;}
  .bar .track {flex:1; background:#2a2a2a; height:12px;}
  .legend {display:flex; height:12px; border:1px solid #3a3a3a;}
  .legend div {flex:1;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background:#1c1c1c; border-color:#3a3a3a !important;
         border-radius:0 !important;}
</style>
""", unsafe_allow_html=True)

df = load_data()
if df.empty:
    st.error("No data returned from EPA AirNow. Please try again later.")
    st.stop()

hours = sorted(df["hour"].dropna().unique())
st.markdown('<div class="head">Santa Ana Air Quality · Raster view '
            '<span>&nbsp;IDW surface from live EPA AirNow stations · ~500 m cells</span></div>',
            unsafe_allow_html=True)

left, center, right = st.columns([1.1, 2.9, 1.45])

# ---------------- controls (under the map) ----------------
with center:
    map_slot = st.container()
    c1, c2, c3, c4 = st.columns([1.5, 2.0, 0.9, 0.9])
    metric = c1.radio("Pollutant", list(FIELDS), horizontal=True, label_visibility="collapsed")
    field = FIELDS[metric]
    hour_txt = c2.select_slider("Hour", options=[pd.Timestamp(h).isoformat() for h in hours],
                                value=pd.Timestamp(hours[-1]).isoformat(),
                                format_func=lambda h: pd.Timestamp(h).strftime("%a %I %p"),
                                label_visibility="collapsed")
    hour = pd.Timestamp(hour_txt)
    alpha = c3.slider("Opacity", 0.2, 0.9, 0.65, 0.05, label_visibility="collapsed")
    scale = c4.radio("Colors", ["EPA", "Stretch"], horizontal=True, label_visibility="collapsed",
                     help="EPA = official AQI colors. Stretch = colors spread over today's lowest to "
                          "highest value, to see small differences on clean days.")
    stretch = scale == "Stretch"

# stations reporting in the chosen hour (one value per station)
pts = (df[df["hour"] == hour].sort_values("ValidTime")
         .groupby("SiteName", as_index=False).tail(1))
grid = idw_grid(pts, field)
sa_val = idw_point(pts, field, SA_LAT, SA_LON)

# ---------------- map: raster overlay + stations ----------------
with map_slot:
    m = folium.Map(location=[SA_LAT, SA_LON], zoom_start=11, min_zoom=10, max_zoom=15,
                   max_bounds=True, min_lat=AOI["s"], max_lat=AOI["n"],
                   min_lon=AOI["w"], max_lon=AOI["e"], control_scale=True,
                   tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                          "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"),
                   attr="Esri, HERE, Garmin, © OpenStreetMap contributors")
    folium.raster_layers.ImageOverlay(
        image=to_rgba(grid, alpha, stretch),
        bounds=[[AOI["s"], AOI["w"]], [AOI["n"], AOI["e"]]],
        mercator_project=True, interactive=False, zindex=1,
    ).add_to(m)
    for r in pts.itertuples():
        v = getattr(r, field)
        folium.CircleMarker([r.lat, r.lon], radius=5, color="#000", weight=1.5, fill=True,
                            fill_color=cat(v)[1], fill_opacity=1,
                            tooltip=f"{r.SiteName}: {fmt(v)} (measured)").add_to(m)
    folium.Marker([SA_LAT, SA_LON], tooltip="Santa Ana",
                  icon=folium.DivIcon(html='<div style="color:#4FC3F7;font-size:22px;'
                                           'text-shadow:0 0 4px #000;transform:translate(-8px,-14px)">★</div>')
                  ).add_to(m)
    clicked = st.session_state.get("clicked")
    if clicked:
        folium.CircleMarker(clicked, radius=8, color="#fff", weight=3, fill=False).add_to(m)
    out = st_folium(m, height=530, use_container_width=True, key="rmap",
                    returned_objects=["last_clicked"])

# remember where the user clicked (any spot on the raster)
lc = (out or {}).get("last_clicked")
if lc and [lc["lat"], lc["lng"]] != st.session_state.get("clicked"):
    st.session_state["clicked"] = [lc["lat"], lc["lng"]]
    st.rerun()

with center:
    valid_now = grid[~np.isnan(grid)]
    if stretch and valid_now.size:
        lo, hi = valid_now.min(), valid_now.max()
        st.markdown('<div class="legend" style="background:linear-gradient(90deg,'
                    'rgb(49,54,149),rgb(33,184,160),rgb(255,230,60),rgb(215,48,39))"></div>'
                    f'<div class="small" style="display:flex;justify-content:space-between">'
                    f'<span>{lo:.0f} (lowest now)</span><span>Stretched colors · {metric}</span>'
                    f'<span>{hi:.0f} (highest now)</span></div>', unsafe_allow_html=True)
    else:
        grad = ",".join(f"rgb({r},{g},{b_}) {100 * x / 300:.0f}%" for x, (r, g, b_) in
                        zip(BREAKS[BREAKS <= 300], RGB[BREAKS <= 300]))
        st.markdown(f'<div class="legend" style="background:linear-gradient(90deg,{grad})"></div>'
                    '<div class="small" style="display:flex;justify-content:space-between">'
                    '<span>0 Good</span><span>51 Moderate</span><span>101 USG</span>'
                    '<span>151 Unhealthy</span><span>201 Very Unhealthy</span><span>300+</span></div>',
                    unsafe_allow_html=True)

# ---------------- LEFT: Santa Ana value + area summary ----------------
with left:
    n, c = cat(sa_val)
    st.markdown(f'<div class="panel" style="border-top:4px solid {c}">'
                f'<div class="label">Santa Ana · {metric}</div>'
                f'<div class="hero" style="color:{c}">{fmt(sa_val)}</div>'
                f'<div style="color:{c};font-weight:700">{n}</div>'
                f'<div style="color:#eee;font-size:0.84rem;margin:6px 0">{ADVICE[n]}</div>'
                f'<div class="small">{pd.Timestamp(hour).strftime("%a %b %d, %I %p")} · '
                f'from {int(pts[field].notna().sum())} stations</div></div>', unsafe_allow_html=True)

    valid = grid[~np.isnan(grid)]
    a1, a2 = st.columns(2)
    for col, label, v in [(a1, "Area max", valid.max() if valid.size else np.nan),
                          (a2, "Area mean", valid.mean() if valid.size else np.nan)]:
        col.markdown(f'<div class="panel"><div class="label">{label}</div>'
                     f'<div class="big" style="color:{cat(v)[1]}">{fmt(v)}</div></div>',
                     unsafe_allow_html=True)

    bars = ""
    if valid.size:
        for lim_lo, (lim, name, h) in zip([0, 50, 100, 150, 200, 300], CATS):
            share = 100 * ((valid > lim_lo) & (valid <= lim)).mean() if lim_lo else 100 * (valid <= lim).mean()
            if share >= 0.5:
                bars += (f'<div class="bar"><span style="width:92px">{name if len(name) < 14 else "Unhealthy (SG)"}</span>'
                         f'<div class="track"><div style="width:{share:.0f}%;background:{h};height:12px"></div></div>'
                         f'<span style="width:34px;text-align:right">{share:.0f}%</span></div>')
    with st.container(height=170, border=True):
        st.markdown('<div class="label" style="text-align:center">Share of area by AQI category</div>'
                    + (bars or '<div class="small">No data</div>'), unsafe_allow_html=True)

# ---------------- RIGHT: clicked point + hourly chart ----------------
with right:
    clicked = st.session_state.get("clicked")
    if clicked:
        v = idw_point(pts, field, clicked[0], clicked[1])
        n, c = cat(v)
        p = pts.dropna(subset=[field]).copy()
        p["km"] = km_between(clicked[0], clicked[1], p["lat"].values, p["lon"].values)
        near = "".join(f'<div class="small" style="text-align:left">• {r.SiteName}: '
                       f'<b style="color:{cat(getattr(r, field))[1]}">{fmt(getattr(r, field))}</b> '
                       f'({r.km:.1f} km)</div>' for r in p.nsmallest(3, "km").itertuples())
        body = (f'<div class="label">Clicked point · {metric}</div>'
                f'<div class="big" style="color:{c}">{fmt(v)}</div>'
                f'<div style="color:{c};font-weight:700;font-size:0.9rem">{n}</div>'
                f'<div class="small">{clicked[0]:.4f}, {clicked[1]:.4f} · estimated</div>'
                f'<div class="label" style="margin-top:6px;text-align:left">Nearest stations (measured)</div>{near}')
    else:
        body = ('<div class="label">Click anywhere on the map</div>'
                '<div class="small" style="margin-top:6px">to see the estimated value at that spot '
                'and the nearest measuring stations.</div>')
    st.markdown(f'<div class="panel" style="min-height:190px">{body}</div>', unsafe_allow_html=True)

    # Santa Ana estimate for every hour (selected hour highlighted)
    rows = []
    for h in hours:
        ph = (df[df["hour"] == h].sort_values("ValidTime").groupby("SiteName", as_index=False).tail(1))
        rows.append({"hour": pd.Timestamp(h).tz_localize(None), "aqi": idw_point(ph, field, SA_LAT, SA_LON),
                     "sel": pd.Timestamp(h) == hour})
    series = pd.DataFrame(rows).dropna()
    series["Category"] = series["aqi"].apply(lambda a: cat(a)[0])
    with st.container(height=330, border=True):
        st.markdown(f'<div class="label" style="text-align:center;padding-bottom:6px">'
                    f'Santa Ana {metric} per hour · selected hour outlined</div>', unsafe_allow_html=True)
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

    st.markdown('<div class="panel small" style="text-align:left">The surface is an IDW estimate between '
                'monitors (closer stations weigh more), shown only within 15 km of a station. Dots are measured values. Data: EPA AirNow '
                '(preliminary, not regulatory).</div>', unsafe_allow_html=True)
