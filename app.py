"""
Santa Ana Air Quality Dashboard  ·  Calidad del Aire en Santa Ana
-------------------------------------------------------------------
A resident-focused dashboard for ONE area of interest: Santa Ana, CA.

  * The map is locked to the area of interest (Orange County) - no global/state view.
  * "Santa Ana right now": Santa Ana has no regulatory monitor inside the city, so the AQI is
    ESTIMATED from nearby EPA AirNow stations with inverse-distance weighting (closer = more weight).
  * Plain-language health advice, EPA colors, English / Español.
  * Click a station on the map, or search it, to see its details and its own 24-hour chart.

Run locally:  python -m streamlit run app.py
"""
import altair as alt
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from folium.plugins import Geocoder
from streamlit_folium import st_folium

# ===============================================================
# 1. AREA OF INTEREST
# ===============================================================
SA_LAT, SA_LON = 33.7455, -117.8677          # Santa Ana (city center)
AOI = {"w": -118.20, "s": 33.45, "e": -117.45, "n": 34.00}   # Orange County + nearby stations
EST_RADIUS_KM = 25                            # stations used for the Santa Ana estimate
BBOX = f"{AOI['w']},{AOI['s']},{AOI['e']},{AOI['n']}"
URL = ("https://services.arcgis.com/cJ9YHowT8TU7DUyn/ArcGIS/rest/services/"
       "Air_Now_Monitor_Data_Public/FeatureServer/0/query")


# ===============================================================
# 2. DATA (EPA AirNow, last 24 hours, area of interest only)
# ===============================================================
@st.cache_data(ttl=1800)   # refresh at most every 30 minutes
def load_data() -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        params = {
            "where": "1=1", "geometry": BBOX,
            "geometryType": "esriGeometryEnvelope", "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "SiteName,OZONEPM_AQI,PM25_AQI,OZONE_AQI,ValidTime",
            "outSR": 4326, "f": "json",
            "resultOffset": offset, "resultRecordCount": 2000,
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
        df.loc[df[c] < 0, c] = np.nan          # negative = no data
    df["SiteName"] = df["SiteName"].fillna("").replace("", "Unnamed station")
    df["dist_km"] = haversine_km(df["lat"], df["lon"], SA_LAT, SA_LON)
    return df


def haversine_km(lat, lon, lat0, lon0):
    lat, lon = np.radians(lat.astype(float)), np.radians(lon.astype(float))
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def idw(frame, col, max_km=EST_RADIUS_KM):
    """Inverse-distance-weighted value at Santa Ana from stations within max_km."""
    f = frame.dropna(subset=[col])
    f = f[f["dist_km"] <= max_km]
    if f.empty:
        return np.nan, 0
    w = 1 / np.maximum(f["dist_km"], 1.0) ** 2
    return float((w * f[col]).sum() / w.sum()), len(f)


# ===============================================================
# 3. AQI CATEGORIES, COLORS, ADVICE (EPA) + LANGUAGE
# ===============================================================
CATS = [
    (50, "Good", "#00E400"),
    (100, "Moderate", "#FFFF00"),
    (150, "Unhealthy for Sensitive Groups", "#FF7E00"),
    (200, "Unhealthy", "#FF0000"),
    (300, "Very Unhealthy", "#8F3F97"),
    (9999, "Hazardous", "#7E0023"),
]


def cat(aqi):
    if aqi is None or pd.isna(aqi):
        return "No data", "#777777"
    for lim, name, hexc in CATS:
        if aqi <= lim:
            return name, hexc


T = {
    "EN": {
        "title": "Santa Ana Air Quality",
        "sub": "Live EPA AirNow data · Orange County, CA",
        "now": "Santa Ana right now",
        "est": "Estimated from {n} stations within {r} km · nearest: {near} ({d} km)",
        "noest": "No station within {r} km is reporting right now.",
        "main": "Main pollutant",
        "pm": "PM2.5 (fine particles)", "oz": "Ozone (smog)",
        "pm_short": "PM2.5 AQI", "oz_short": "Ozone AQI",
        "peak": "24-h peak", "chg": "Change vs 24 h ago",
        "better": "better", "worse": "worse", "same": "no change",
        "stations": "Stations by AQI · distance from Santa Ana",
        "chart": "Santa Ana estimated AQI per hour",
        "chart_sel": "{s} · AQI per hour",
        "updated": "Last updated",
        "search": "🔍 Search a station…", "reset": "↺ Reset",
        "tabs": ["Overall AQI", "PM2.5", "Ozone"],
        "legend": "AQI scale",
        "selected": "Selected station",
        "lastread": "last reading", "vs24": "vs 24 h ago",
        "note": ("Data: EPA AirNow (preliminary, not regulatory). Santa Ana value is an estimate "
                 "from nearby monitors. Click a circle or search a station for details."),
        "no_view": "No stations in view.",
        "time": "Time", "aqi": "AQI", "category": "Category",
    },
    "ES": {
        "title": "Calidad del Aire en Santa Ana",
        "sub": "Datos en vivo de EPA AirNow · Condado de Orange, CA",
        "now": "Santa Ana ahora",
        "est": "Estimado con {n} estaciones a menos de {r} km · más cercana: {near} ({d} km)",
        "noest": "Ninguna estación a menos de {r} km está reportando ahora.",
        "main": "Contaminante principal",
        "pm": "PM2.5 (partículas finas)", "oz": "Ozono (smog)",
        "pm_short": "ICA PM2.5", "oz_short": "ICA Ozono",
        "peak": "Máximo 24 h", "chg": "Cambio vs hace 24 h",
        "better": "mejor", "worse": "peor", "same": "sin cambio",
        "stations": "Estaciones por ICA · distancia de Santa Ana",
        "chart": "ICA estimado en Santa Ana por hora",
        "chart_sel": "{s} · ICA por hora",
        "updated": "Última actualización",
        "search": "🔍 Buscar estación…", "reset": "↺ Reiniciar",
        "tabs": ["ICA general", "PM2.5", "Ozono"],
        "legend": "Escala del ICA",
        "selected": "Estación seleccionada",
        "lastread": "última lectura", "vs24": "vs hace 24 h",
        "note": ("Datos: EPA AirNow (preliminares, no regulatorios). El valor de Santa Ana es un "
                 "estimado de monitores cercanos. Haga clic en un círculo o busque una estación."),
        "no_view": "No hay estaciones en la vista.",
        "time": "Hora", "aqi": "ICA", "category": "Categoría",
    },
}
CAT_ES = {"Good": "Buena", "Moderate": "Moderada",
          "Unhealthy for Sensitive Groups": "Insalubre para grupos sensibles",
          "Unhealthy": "Insalubre", "Very Unhealthy": "Muy insalubre",
          "Hazardous": "Peligrosa", "No data": "Sin datos"}
ADVICE = {
    "EN": {
        "Good": "Air is clean. A good day to be active outside.",
        "Moderate": "Acceptable for most people. Unusually sensitive people may want to ease off long or hard outdoor activity.",
        "Unhealthy for Sensitive Groups": "Children, older adults, and people with asthma, heart or lung disease should cut back on long or hard outdoor activity.",
        "Unhealthy": "Everyone should reduce long or hard outdoor activity; sensitive groups should avoid it.",
        "Very Unhealthy": "Everyone should avoid long or hard outdoor activity.",
        "Hazardous": "Everyone should avoid outdoor activity.",
        "No data": "No current readings nearby.",
    },
    "ES": {
        "Good": "El aire está limpio. Buen día para actividades al aire libre.",
        "Moderate": "Aceptable para la mayoría. Las personas muy sensibles pueden reducir las actividades largas o intensas al aire libre.",
        "Unhealthy for Sensitive Groups": "Niños, adultos mayores y personas con asma o enfermedades del corazón o los pulmones deben reducir las actividades largas o intensas al aire libre.",
        "Unhealthy": "Todos deben reducir las actividades largas o intensas al aire libre; los grupos sensibles deben evitarlas.",
        "Very Unhealthy": "Todos deben evitar las actividades largas o intensas al aire libre.",
        "Hazardous": "Todos deben evitar las actividades al aire libre.",
        "No data": "No hay lecturas actuales cerca.",
    },
}


def fmt(v):
    return "–" if v is None or pd.isna(v) else f"{int(round(v))}"


# ===============================================================
# 4. PAGE STYLE (dark, JHU-like panels)
# ===============================================================
st.set_page_config(page_title="Santa Ana Air Quality", page_icon="🌫️", layout="wide")
st.markdown("""
<style>
  .stApp {background:#000;}
  header[data-testid="stHeader"] {background:#000;}
  .block-container {padding:2.6rem 0.8rem 0 0.8rem; max-width:100%;}
  div[data-testid="stHorizontalBlock"] {gap:0.4rem;}
  div[data-testid="stVerticalBlock"] {gap:0.4rem;}
  .panel {background:#1c1c1c; border:1px solid #3a3a3a; padding:6px 10px; text-align:center;}
  .label {color:#ddd; font-size:0.85rem; text-align:center;}
  .small {color:#aaa; font-size:0.76rem;}
  .big {font-size:2.2rem; font-weight:700; line-height:1.1; text-align:center;}
  .hero {font-size:4.2rem; font-weight:800; line-height:1; text-align:center;}
  .row {border-bottom:1px solid #333; padding:3px 2px; font-size:0.86rem; text-align:left;}
  .row b {display:inline-block; min-width:34px;}
  .name {color:#eee;}
  .head {background:#1c1c1c; border:1px solid #3a3a3a; color:#fff; padding:3px 12px;
         font-size:1.25rem;}
  .head span {color:#aaa; font-size:0.8rem;}
  .note {color:#aaa; font-size:0.78rem; text-align:left;}
  .legend {display:flex; height:14px; border:1px solid #3a3a3a;}
  .legend div {flex:1;}
  .legend-lbl {display:flex; font-size:0.68rem; color:#ccc;}
  .legend-lbl div {flex:1; text-align:center;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background:#1c1c1c; border-color:#3a3a3a !important;
         border-radius:0 !important;}
  div[role="radiogroup"] {justify-content:center;}
</style>
""", unsafe_allow_html=True)

df = load_data()
if df.empty:
    st.error("No data returned from EPA AirNow. Please try again later.")
    st.stop()

latest = (df.sort_values("ValidTime").groupby("SiteName", as_index=False).tail(1)
            .reset_index(drop=True))
updated = df["ValidTime"].max()
ss = st.session_state


def reset_view():
    ss["search"] = None
    ss["selected"] = None
    ss["ver"] = ss.get("ver", 0) + 1     # fresh map = back to the default Santa Ana view


# ---------------- HEADER: title · language · search · reset ----------------
h1, h2, h3, h4 = st.columns([2.7, 0.75, 1.1, 0.45])
lang = h2.radio("Language", ["EN", "ES"], horizontal=True, label_visibility="collapsed",
                format_func=lambda x: "English" if x == "EN" else "Español")
L = T[lang]
catname = (lambda n: CAT_ES[n]) if lang == "ES" else (lambda n: n)
h1.markdown(f'<div class="head">{L["title"]} &nbsp;<span>{L["sub"]}</span></div>',
            unsafe_allow_html=True)
searched = h3.selectbox("Search", sorted(latest["SiteName"].unique()), index=None,
                        placeholder=L["search"], label_visibility="collapsed", key="search")
h4.button(L["reset"], on_click=reset_view, use_container_width=True)
map_key = f"map_{ss.get('ver', 0)}"

if searched and searched != ss.get("prev_search"):
    ss["selected"] = searched
ss["prev_search"] = searched
picked = ss.get("selected")
picked_row = latest[latest["SiteName"] == picked].head(1) if picked else latest.iloc[0:0]

left, center, right = st.columns([1.2, 2.75, 1.55])

# ===============================================================
# CENTER: map locked to the area of interest + tabs + legend
# ===============================================================
FIELDS = {L["tabs"][0]: "OZONEPM_AQI", L["tabs"][1]: "PM25_AQI", L["tabs"][2]: "OZONE_AQI"}
with center:
    map_slot = st.container()
    tab = st.radio("Map", list(FIELDS), horizontal=True, label_visibility="collapsed")
    field = FIELDS[tab]

with map_slot:
    m = folium.Map(
        location=[SA_LAT, SA_LON], zoom_start=11, min_zoom=10, max_zoom=15,
        max_bounds=True, min_lat=AOI["s"], max_lat=AOI["n"], min_lon=AOI["w"], max_lon=AOI["e"],
        control_scale=True,
        tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
               "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"),
        attr="Esri, HERE, Garmin, © OpenStreetMap contributors",
    )
    # estimate radius around Santa Ana + Santa Ana label
    folium.Circle([SA_LAT, SA_LON], radius=EST_RADIUS_KM * 1000, color="#4FC3F7", weight=1,
                  dash_array="6", fill=False,
                  tooltip=f"{EST_RADIUS_KM} km").add_to(m)
    folium.Marker(
        [SA_LAT, SA_LON],
        icon=folium.DivIcon(html='<div style="color:#4FC3F7;font-size:22px;'
                                 'text-shadow:0 0 4px #000;transform:translate(-8px,-14px)">★</div>'),
        tooltip="Santa Ana",
    ).add_to(m)
    for r in latest.itertuples():
        v = getattr(r, field)
        cname, color = cat(v)
        folium.CircleMarker(
            [r.lat, r.lon], radius=5 if pd.isna(v) else max(7, min(v / 4, 26)),
            color=color, weight=1, fill=True, fill_color=color,
            fill_opacity=0.25 if pd.isna(v) else 0.75,
            popup=folium.Popup(f"<b>{r.SiteName}</b><br>{tab}: {fmt(v)} · {catname(cname)}"
                               f"<br>{r.dist_km:.0f} km", max_width=240),
        ).add_to(m)
    Geocoder(collapsed=True, add_marker=False, position="topright").add_to(m)
    fly_to, fly_zoom = None, None
    if len(picked_row):
        pr = picked_row.iloc[0]
        folium.CircleMarker([pr.lat, pr.lon], radius=30, color="#ffffff", weight=3,
                            fill=False, dash_array="6").add_to(m)
        fly_to, fly_zoom = [pr.lat, pr.lon], 12
    out = st_folium(m, height=545, use_container_width=True, key=map_key,
                    returned_objects=["bounds", "last_object_clicked"],
                    center=fly_to, zoom=fly_zoom)

# map click -> select nearest station
clk = (out or {}).get("last_object_clicked")
if clk and clk != ss.get("prev_click"):
    ss["prev_click"] = clk
    d = (latest["lat"] - clk["lat"]) ** 2 + (latest["lon"] - clk["lng"]) ** 2
    if len(d) and d.min() < 0.001:
        ss["selected"] = latest.loc[d.idxmin(), "SiteName"]
        st.rerun()

# filter lists to the map view
b = (out or {}).get("bounds")
if b and b.get("_southWest") and b.get("_northEast"):
    view = latest[latest["lat"].between(b["_southWest"]["lat"], b["_northEast"]["lat"])
                  & latest["lon"].between(b["_southWest"]["lng"], b["_northEast"]["lng"])]
else:
    view = latest

with center:
    # AQI legend (so anyone can read the colors)
    names = [catname(n) for _, n, _ in CATS]
    st.markdown(
        f'<div class="small" style="text-align:left">{L["legend"]}: 0–50 · 51–100 · 101–150 · '
        f'151–200 · 201–300 · 301+</div>'
        '<div class="legend">' + "".join(f'<div style="background:{h}"></div>' for _, _, h in CATS)
        + '</div><div class="legend-lbl">' + "".join(f"<div>{n}</div>" for n in names) + "</div>",
        unsafe_allow_html=True)

# ===============================================================
# Santa Ana estimate (now + per hour)
# ===============================================================
now_aqi, n_used = idw(latest, "OZONEPM_AQI")
now_pm, _ = idw(latest, "PM25_AQI")
now_oz, _ = idw(latest, "OZONE_AQI")
near = latest.dropna(subset=["OZONEPM_AQI"]).sort_values("dist_km").head(1)

hourly = df.copy()
hourly["hour"] = hourly["ValidTime"].dt.floor("h")
_h = hourly.dropna(subset=["OZONEPM_AQI"])
_h = _h[_h["dist_km"] <= EST_RADIUS_KM].copy()
_h["w"] = 1 / np.maximum(_h["dist_km"], 1.0) ** 2
_h["wv"] = _h["w"] * _h["OZONEPM_AQI"]
est = _h.groupby("hour")[["wv", "w"]].sum()
est = (est["wv"] / est["w"]).rename("aqi").reset_index()   # IDW estimate for each hour

# ===============================================================
# LEFT: "Santa Ana right now" + station list
# ===============================================================
with left:
    cname, color = cat(now_aqi)
    if pd.notna(now_pm) or pd.notna(now_oz):
        main = L["pm"] if (pd.notna(now_pm) and (pd.isna(now_oz) or now_pm >= now_oz)) else L["oz"]
    else:
        main = "–"
    if n_used and len(near):
        est_txt = L["est"].format(n=n_used, r=EST_RADIUS_KM, near=near.iloc[0].SiteName,
                                  d=f"{near.iloc[0].dist_km:.0f}")
    else:
        est_txt = L["noest"].format(r=EST_RADIUS_KM)
    st.markdown(
        f'<div class="panel" style="border-top:4px solid {color}">'
        f'<div class="label">{L["now"]}</div>'
        f'<div class="hero" style="color:{color}">{fmt(now_aqi)}</div>'
        f'<div style="color:{color};font-weight:700;font-size:1.05rem">{catname(cname)}</div>'
        f'<div class="label" style="margin-top:4px">{L["main"]}: <b style="color:#fff">{main}</b></div>'
        f'<div style="color:#eee;font-size:0.86rem;margin:6px 2px">{ADVICE[lang][cname]}</div>'
        f'<div class="small">{est_txt}</div></div>',
        unsafe_allow_html=True)

    rows = ""
    for r in view.dropna(subset=[field]).sort_values(field, ascending=False).itertuples():
        v = getattr(r, field)
        rows += (f'<div class="row"><b style="color:{cat(v)[1]}">{int(v)}</b> '
                 f'<span class="name">{r.SiteName}</span> '
                 f'<span class="small">· {r.dist_km:.0f} km</span></div>')
    with st.container(height=330, border=True):
        st.markdown(f'<div class="label">{L["stations"]}</div>' + (rows or
                    f'<div class="note">{L["no_view"]}</div>'), unsafe_allow_html=True)

# ===============================================================
# RIGHT: key numbers + hourly chart + last updated
# ===============================================================
with right:
    k1, k2 = st.columns(2)
    k1.markdown(f'<div class="panel"><div class="label">{L["pm_short"]}</div>'
                f'<div class="big" style="color:{cat(now_pm)[1]}">{fmt(now_pm)}</div></div>',
                unsafe_allow_html=True)
    k2.markdown(f'<div class="panel"><div class="label">{L["oz_short"]}</div>'
                f'<div class="big" style="color:{cat(now_oz)[1]}">{fmt(now_oz)}</div></div>',
                unsafe_allow_html=True)
    k3, k4 = st.columns(2)
    if len(est):
        pk = est.loc[est["aqi"].idxmax()]
        k3.markdown(f'<div class="panel"><div class="label">{L["peak"]}</div>'
                    f'<div class="big" style="color:{cat(pk.aqi)[1]}">{fmt(pk.aqi)}</div>'
                    f'<div class="small">{pk.hour.strftime("%a %I %p")}</div></div>',
                    unsafe_allow_html=True)
        ch = est["aqi"].iloc[-1] - est["aqi"].iloc[0]
        arrow, colr, word = (("▲", "#FF7E00", L["worse"]) if ch > 0.5 else
                             ("▼", "#00E400", L["better"]) if ch < -0.5 else ("■", "#bbb", L["same"]))
        k4.markdown(f'<div class="panel"><div class="label">{L["chg"]}</div>'
                    f'<div class="big" style="color:{colr}">{arrow} {abs(int(round(ch)))}</div>'
                    f'<div class="small">{word}</div></div>', unsafe_allow_html=True)

    # chart: Santa Ana estimate, or the selected station's own 24 hours
    if len(picked_row):
        src = hourly[hourly["SiteName"] == picked].dropna(subset=["OZONEPM_AQI"])
        series = src.groupby("hour", as_index=False)["OZONEPM_AQI"].max().rename(
            columns={"OZONEPM_AQI": "aqi"})
        title = L["chart_sel"].format(s=picked)
    else:
        series, title = est, L["chart"]
    with st.container(height=290, border=True):
        st.markdown(f'<div class="label" style="padding-bottom:6px">{title}</div>',
                    unsafe_allow_html=True)
        if len(series):
            data = series.copy()
            data["hour"] = data["hour"].dt.tz_localize(None)
            data["aqi"] = data["aqi"].round(0)
            data["Category"] = data["aqi"].apply(lambda a: catname(cat(a)[0]))
            order = [catname(n) for _, n, _ in CATS]
            hover = alt.selection_point(on="mouseover", empty=True, clear="mouseout")
            bars = alt.Chart(data).mark_bar(width={"band": 0.8}).encode(
                x=alt.X("yearmonthdatehours(hour):T", title=None,
                        axis=alt.Axis(format="%I %p", labelColor="#ccc")),
                y=alt.Y("aqi:Q", title=None, axis=alt.Axis(labelColor="#ccc")),
                color=alt.Color("Category:N", legend=None,
                                scale=alt.Scale(domain=order, range=[h for _, _, h in CATS])),
                opacity=alt.condition(hover, alt.value(1.0), alt.value(0.4)),
                tooltip=[alt.Tooltip("hour:T", title=L["time"], format="%a %I %p"),
                         alt.Tooltip("aqi:Q", title=L["aqi"]),
                         alt.Tooltip("Category:N", title=L["category"])],
            ).add_params(hover).properties(height=225).configure(background="transparent")
            st.altair_chart(bars, width="stretch")

    st.markdown(f'<div class="panel"><div class="label">{L["updated"]}</div>'
                f'<div style="color:#fff;font-weight:700">{updated.strftime("%m/%d/%Y · %I:%M %p")}'
                f'</div></div>', unsafe_allow_html=True)

# ===============================================================
# CENTER bottom: selected station details, or data note
# ===============================================================
with center:
    if len(picked_row):
        pr = picked_row.iloc[0]
        cn, cc = cat(pr.OZONEPM_AQI)
        h = df[df["SiteName"] == pr.SiteName].dropna(subset=["OZONEPM_AQI"]).sort_values("ValidTime")
        chg = (h["OZONEPM_AQI"].iloc[-1] - h["OZONEPM_AQI"].iloc[0]) if len(h) else 0
        st.markdown(
            f'<div class="panel" style="text-align:left"><div class="note">'
            f'<b style="color:#fff">📍 {L["selected"]}: {pr.SiteName}</b> ({pr.dist_km:.0f} km) · '
            f'<b style="color:{cc}">AQI {fmt(pr.OZONEPM_AQI)} · {catname(cn)}</b> · '
            f'PM2.5 <b style="color:{cat(pr.PM25_AQI)[1]}">{fmt(pr.PM25_AQI)}</b> · '
            f'{"Ozono" if lang == "ES" else "Ozone"} <b style="color:{cat(pr.OZONE_AQI)[1]}">{fmt(pr.OZONE_AQI)}</b> · '
            f'{"▲" if chg > 0 else "▼" if chg < 0 else "■"} {abs(int(chg))} {L["vs24"]} · '
            f'{L["lastread"]} {pr.ValidTime.strftime("%I %p")}<br>{ADVICE[lang][cn]}</div></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="panel"><div class="note">{L["note"]}</div></div>',
                    unsafe_allow_html=True)
