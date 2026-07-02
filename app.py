"""
EarthGuard Energy AI — Hugging Face Spaces Edition
====================================================
Single-file deployment: all backend logic (MPC Sentinel-2 query,
OSM Overpass asset fetch, risk scoring) merged inline into Streamlit.
No FastAPI, no nginx, no separate process — just one file.

Data sources (all free, no API key needed):
  - Sentinel-2 L2A via Microsoft Planetary Computer (STAC, windowed COG read)
  - OpenStreetMap via Overpass API (global O&G infrastructure)
"""

import streamlit as st
import pystac_client
import planetary_computer
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
import numpy as np
import requests
import folium
from streamlit_folium import st_folium
from datetime import date, timedelta

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EarthGuard Energy AI",
    page_icon="🛢️",
    layout="wide",
)

# ── constants ──────────────────────────────────────────────────────────────────
SITES = {
    "Permian Basin, Texas, USA 🇺🇸":        (31.90, -102.50, 0.20),
    "Hassi Messaoud Oil Field, Algeria 🇩🇿": (31.70,    6.00, 0.20),
    "Niger Delta, Nigeria 🇳🇬":             ( 5.50,    6.00, 0.20),
    "Athabasca Oil Sands, Canada 🇨🇦":      (57.00,  -111.50, 0.25),
    "Bombay High, India (offshore) 🇮🇳":    (19.10,   71.50, 0.20),
}

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# ── helper functions (previously in backend/) ──────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_methane_index(bbox, start_str, end_str):
    """
    Query MPC for the least-cloudy Sentinel-2 scene in the window,
    read only the AOI byte-range for B11 + B12, compute SWIR ratio.

    Returns (stats_dict, acquisition_date_str | None).
    stats_dict keys: anomaly_pct, threshold, mean_ratio, scene_cloud_pct
    """
    try:
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{start_str}/{end_str}",
            query={"eo:cloud_cover": {"lt": 25}},
            max_items=30,
        )
        items = list(search.item_collection())
    except Exception as e:
        return {"error": str(e)}, None

    if not items:
        return {"error": "no_scenes"}, None

    item = sorted(items, key=lambda i: i.properties.get("eo:cloud_cover", 100))[0]
    scene_cloud = item.properties.get("eo:cloud_cover", "?")

    try:
        b11_href = item.assets["B11"].href
        b12_href = item.assets["B12"].href

        with rasterio.open(b11_href) as src11, rasterio.open(b12_href) as src12:
            bbox_11 = transform_bounds("EPSG:4326", src11.crs, *bbox)
            win11   = from_bounds(*bbox_11, transform=src11.transform)
            b11     = src11.read(1, window=win11, boundless=True,
                                 fill_value=0).astype("float32")

            bbox_12 = transform_bounds("EPSG:4326", src12.crs, *bbox)
            win12   = from_bounds(*bbox_12, transform=src12.transform)
            b12     = src12.read(1, window=win12, boundless=True,
                                 fill_value=0).astype("float32")
    except Exception as e:
        return {"error": f"raster_read: {e}"}, None

    h = min(b11.shape[0], b12.shape[0])
    w = min(b11.shape[1], b12.shape[1])
    b11, b12 = b11[:h, :w], b12[:h, :w]

    valid = b11 > 0
    ratio = np.where(valid, b12 / np.where(valid, b11, 1), 0).astype("float32")

    valid_ratio = ratio[valid]
    if valid_ratio.size == 0:
        return {"error": "all_zero"}, None

    threshold    = float(np.nanpercentile(valid_ratio, 95))
    anomaly_pct  = float((valid_ratio > threshold).mean() * 100)
    mean_ratio   = float(np.nanmean(valid_ratio))

    return {
        "anomaly_pct":     anomaly_pct,
        "threshold":       threshold,
        "mean_ratio":      mean_ratio,
        "scene_cloud_pct": scene_cloud,
    }, item.datetime.strftime("%Y-%m-%d")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_osm_assets(bbox):
    """
    Pull oil & gas infrastructure from OSM Overpass for the AOI.
    Returns dict with count + list of features (lat, lon, tags).
    """
    west, south, east, north = bbox
    query = f"""
    [out:json][timeout:25];
    (
      node["man_made"="petroleum_well"]({south},{west},{north},{east});
      node["industrial"="oil"]({south},{west},{north},{east});
      node["industrial"="gas"]({south},{west},{north},{east});
      node["man_made"="oil_well"]({south},{west},{north},{east});
      way["industrial"="oil"]({south},{west},{north},{east});
      way["man_made"="pipeline"]({south},{west},{north},{east});
      way["pipeline"="oil"]({south},{west},{north},{east});
      way["pipeline"="gas"]({south},{west},{north},{east});
    );
    out center;
    """
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return {"count": 0, "features": [], "error": str(e)}

    features = []
    for el in data.get("elements", []):
        if el["type"] == "node" and "lat" in el:
            lat2, lon2 = el["lat"], el["lon"]
        elif "center" in el:
            lat2, lon2 = el["center"]["lat"], el["center"]["lon"]
        else:
            continue
        features.append({
            "id":   el["id"],
            "type": el["type"],
            "tags": el.get("tags", {}),
            "lat":  lat2,
            "lon":  lon2,
        })
    return {"count": len(features), "features": features}


def compute_risk(methane_stats, asset_data):
    """
    Transparent weighted risk score (0-1).
    Weights are ILLUSTRATIVE PLACEHOLDERS — not validated against ground truth.
    """
    anomaly_pct  = methane_stats.get("anomaly_pct", 0) or 0
    asset_count  = asset_data.get("count", 0)

    methane_norm = min(anomaly_pct / 5.0,  1.0)   # 5% anomaly → max
    asset_norm   = min(asset_count  / 10.0, 1.0)  # 10 assets  → max

    score = 0.6 * methane_norm + 0.4 * asset_norm
    return round(score, 3)


def risk_label(score):
    if score >= 0.7:
        return "🔴 HIGH"
    elif score >= 0.4:
        return "🟡 MEDIUM"
    else:
        return "🟢 LOW"


# ── UI ─────────────────────────────────────────────────────────────────────────

st.title("🛢️ EarthGuard Energy AI")
st.caption(
    "Satellite methane screening · OSM infrastructure overlay · "
    "Transparent risk score — 100% free infrastructure, no API keys."
)

# sidebar controls
with st.sidebar:
    st.header("⚙️ Parameters")
    site_name = st.selectbox("Oil & gas site", list(SITES.keys()))
    lat, lon, half_deg = SITES[site_name]
    bbox = [lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg]

    default_end   = date.today()
    default_start = default_end - timedelta(days=90)
    start = st.date_input("Search window start", value=default_start)
    end   = st.date_input("Search window end",   value=default_end)

    run = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**How it works**")
    st.markdown(
        "1. MPC STAC finds least-cloudy Sentinel-2 scene\n"
        "2. Rasterio streams only the AOI window (~5–20 MB, not the full ~800 MB scene)\n"
        "3. B12/B11 SWIR ratio flags potential methane anomalies\n"
        "4. OSM Overpass fetches nearby O&G infrastructure\n"
        "5. Risk score combines both signals"
    )
    st.divider()
    st.caption(
        "⚠️ Screening-level only. Risk weights are placeholder values, "
        "not calibrated to ground truth."
    )

# main panel — show map immediately, results after run
tab_map, tab_method, tab_roadmap = st.tabs(["📍 Analysis", "📖 Method", "🗺️ Roadmap"])

with tab_map:
    if not run:
        # show base map so the page isn't blank on load
        fmap = folium.Map(location=[lat, lon], zoom_start=7, tiles="CartoDB positron")
        folium.Marker([lat, lon], tooltip=site_name,
                      icon=folium.Icon(color="blue")).add_to(fmap)
        folium.Rectangle(
            bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
            color="blue", fill=False, tooltip="AOI"
        ).add_to(fmap)
        st_folium(fmap, width=900, height=480, key="base_map")
        st.info("Select a site and date window in the sidebar, then click **▶ Run Analysis**.")

    else:
        with st.spinner("🛰️ Querying Planetary Computer for Sentinel-2 scene..."):
            methane_stats, acq_date = fetch_methane_index(
                bbox, start.isoformat(), end.isoformat()
            )

        # handle errors
        if "error" in methane_stats:
            err = methane_stats["error"]
            if err == "no_scenes":
                st.warning(
                    "No cloud-free Sentinel-2 scene found (cloud cover < 25%) "
                    "in the selected window. Try widening the date range to 3+ months."
                )
            else:
                st.error(f"Sentinel-2 query failed: {err}")
            st.stop()

        with st.spinner("🗺️ Fetching OSM oil & gas infrastructure..."):
            asset_data = fetch_osm_assets(tuple(bbox))

        risk_score = compute_risk(methane_stats, asset_data)

        # ── metrics row ──
        st.success(f"✅ Sentinel-2 scene: {acq_date}  |  Cloud cover: {methane_stats['scene_cloud_pct']}%")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("SWIR anomaly pixels", f"{methane_stats['anomaly_pct']:.2f}%",
                  help="% of valid pixels above the 95th-percentile B12/B11 ratio")
        c2.metric("Mean B12/B11 ratio",  f"{methane_stats['mean_ratio']:.3f}",
                  help="Higher values indicate more SWIR energy in B12 relative to B11")
        c3.metric("O&G assets (OSM)",    asset_data["count"],
                  help="OSM-tagged petroleum wells, pipelines, industrial oil/gas in AOI")
        c4.metric("Risk score",          f"{risk_score}  {risk_label(risk_score)}",
                  help="0.6 × methane component + 0.4 × asset density (placeholder weights)")

        # ── map ──
        fmap = folium.Map(location=[lat, lon], zoom_start=9, tiles="CartoDB positron")

        folium.Marker(
            [lat, lon], tooltip=site_name,
            icon=folium.Icon(color="red", icon="industry", prefix="fa")
        ).add_to(fmap)

        folium.Rectangle(
            bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
            color="orange", fill=True, fill_opacity=0.05,
            tooltip=f"AOI — {methane_stats['anomaly_pct']:.2f}% SWIR anomaly"
        ).add_to(fmap)

        for f in asset_data["features"]:
            name = f["tags"].get("name") or f["tags"].get("man_made") or f["type"]
            folium.CircleMarker(
                [f["lat"], f["lon"]],
                radius=5, color="#e67e22",
                fill=True, fill_opacity=0.8,
                tooltip=f"OSM: {name}"
            ).add_to(fmap)

        st_folium(fmap, width=900, height=500, key="result_map")

        # ── risk breakdown ──
        with st.expander("📊 Risk score breakdown"):
            st.markdown(f"""
| Component | Raw value | Normalized (0–1) | Weight | Contribution |
|---|---|---|---|---|
| Methane anomaly % | {methane_stats['anomaly_pct']:.2f}% | {min(methane_stats['anomaly_pct']/5.0,1):.2f} | 0.60 | {0.6*min(methane_stats['anomaly_pct']/5.0,1):.3f} |
| Asset density (OSM count) | {asset_data['count']} | {min(asset_data['count']/10.0,1):.2f} | 0.40 | {0.4*min(asset_data['count']/10.0,1):.3f} |
| **Total risk score** | | | | **{risk_score}** |

_Normalization: methane anomaly saturates at 5%, asset density saturates at 10 assets.
Weights are illustrative placeholders pending domain validation._
            """)

with tab_method:
    st.markdown("""
### What this app actually does

**Methane screening (Sentinel-2 SWIR ratio)**

Sentinel-2 bands B11 (1610 nm) and B12 (2190 nm) sit in shortwave infrared
wavelengths where methane gas absorbs radiation. A higher B12/B11 ratio can
indicate anomalous SWIR energy, consistent with a methane enhancement above
the surface.

This is a **screening-level index**, not a calibrated methane concentration
retrieval. True quantification needs:
- TROPOMI L2 CH₄ column data (also on Planetary Computer) for regional context
- GHGSat or Carbon Mapper high-resolution retrieval for plume-level confirmation
- Wind dispersion modelling (ERA5) to back-calculate source flux

**No data is downloaded in bulk.** Every run streams only the AOI byte-range
from Azure Blob Storage via Planetary Computer's STAC API (typically 5–20 MB
per band, not the full ~800 MB Sentinel-2 tile).

**OSM infrastructure overlay**

OpenStreetMap's Overpass API provides global coverage of tagged petroleum
wells, pipelines, and industrial oil/gas facilities. Coverage quality varies
by region — the Permian Basin and North Sea have dense coverage; West Africa
and parts of MENA are sparser.

**Risk score**

A transparent weighted sum of two normalized signals. The weights (0.6/0.4)
and normalization thresholds (5% anomaly = max, 10 assets = max) are
deliberately simple and not calibrated against incident data. The purpose is
to demonstrate multi-source signal integration, not to claim a validated model.
    """)

with tab_roadmap:
    st.markdown("""
### EarthGuard v1 → v5 roadmap

| Version | Module | Data | Status |
|---|---|---|---|
| **v1** | Methane SWIR screening | Sentinel-2 L2A | ✅ Live |
| **v1** | OSM asset overlay | OpenStreetMap Overpass | ✅ Live |
| **v1** | Transparent risk score | Weighted formula | ✅ Live |
| **v2** | Gas flare monitoring | VIIRS Nightfire (NOAA/EOG) | 🔜 |
| **v2** | Vegetation stress around assets | Sentinel-2 NDVI/NDWI/NBR | 🔜 |
| **v3** | Regional methane cross-check | Sentinel-5P TROPOMI L2 CH₄ (MPC) | 🔜 |
| **v3** | False-alarm wind gating | ERA5 wind speed (MPC) | 🔜 |
| **v4** | Oil spill detection | Sentinel-1 SAR (MPC) | 📋 Planned |
| **v5** | Auto ESG report | Claude API on structured JSON | 📋 Planned |

_InSAR subsidence (Sentinel-1 SLC + MintPy) is tracked separately — it
requires a different processing stack and is not part of the v1–v5 web app._
    """)

# ── footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "**Data**: ESA Copernicus Sentinel-2 L2A via "
    "[Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) · "
    "Infrastructure: © OpenStreetMap contributors (Overpass API) · "
    "**Code**: [github.com/sobhan/earthguard-energy-ai](https://github.com) · "
    "**Screening-level only — not for regulatory or compliance use.**"
)
