# Gulf Marine & Coastal Facilities — Working Demo

Interactive map demo built with **Streamlit** and **Folium** showing the Gulf coastline, coastal/offshore oil & gas facilities, and individual surface ocean variables from the **CMEMS-MOD** physics dataset (`50` hourly frames, `2026-11-01` to `2026-11-03` UTC, surface depth `0.49 m`).

## Features (Demo 1)

- **Base Map**: Switch between CartoDB Positron, CartoDB Dark Matter, OpenStreetMap, and Esri Satellite.
- **Coastline (`Areas Lines Points/coastline.gpkg`)**: Toggleable Gulf coastline overlay.
- **Facilities (`Areas Lines Points/gulf_facilities.gpkg`)**: Toggleable facility markers with country filtering and click popups (name, country, production, products, coordinates).
- **CMEMS-MOD Variables (`Calculation Data/cmems_mod_50frame.nc`)**: Single-variable selector so each variable is viewed separately:
  - `None` (base map, coastline, and facilities only)
  - `Currents` (`uo` + `vo` speed heatmap & directional arrows)
  - `Temperature` (`thetao`, °C)
  - `Salinity` (`so`, PSU)
  - `Sea Surface Height` (`zos`, m)
  - Individual velocity components (`uo`, `vo`)
- **Time Control**: Step through any of the `50` hourly frames or view the `50`-frame mean.

## Project Structure

- `app.py` — Streamlit + Folium interactive map application
- `requirements.txt` — Python dependencies
- `Areas Lines Points/` — Gulf vector layers (`coastline.gpkg`, `gulf_facilities.gpkg`, etc.)
- `Calculation Data/cmems_mod_50frame.nc` — 50-frame CMEMS-MOD surface dataset (`~11.2 MiB`, GitHub-safe)
- `Python/` — Exploratory Jupyter notebooks (`gulf_analysis.ipynb`, `gulf2.ipynb`, educational notebooks)
- `Literature/` — Reference papers (PDFs)
- `Country Files/` — Per-country clipped polygons and 12/24 NM coastal zones

> **Note on large raw files:** Files larger than GitHub's `100 MiB` limit (such as the full month `cmems_mod_glo_phy_anfc_*.nc` file and `Geofabric Raw Data/*.osm.pbf`) are excluded via `.gitignore`.

## How to Run Locally

1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. Start the demo:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## How to Push to GitHub

1. Create a new empty repository on GitHub (do **not** initialize with README/gitignore on GitHub).
2. In this project folder, connect your remote and push:
   ```bash
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git branch -M main
   git push -u origin main
   ```
