---
title: EarthGuard Energy AI
emoji: 🛢️
colorFrom: orange
colorTo: red
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---

# EarthGuard Energy AI

Satellite-based environmental intelligence for oil & gas assets.

**What it does:**
- Streams Sentinel-2 SWIR band-ratio methane screening index live from Microsoft Planetary Computer (windowed read — no bulk download)
- Overlays real OSM oil & gas infrastructure (wells, pipelines) via Overpass API
- Computes a transparent risk score combining both signals

**100% free infrastructure. No API keys. No bulk downloads.**

Data: ESA Copernicus Sentinel-2 L2A · OpenStreetMap contributors

> Screening-level only — not for regulatory or compliance use.
