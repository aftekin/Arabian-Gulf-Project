# Gulf Marine & Coastal Facilities — Working Demo

Interactive map demo showing the Gulf coastline, coastal/offshore oil & gas facilities, and individual surface ocean variables from the **CMEMS-MOD** physics dataset (`50` hourly frames, `2026-11-01` to `2026-11-03` UTC, surface depth `0.49 m`).

It is available in two forms:
1. **GitHub Pages Web App (`docs/`)** — runs directly in your browser from GitHub (no Python installation required).
2. **Local Streamlit App (`app.py`)** — reads directly from the GeoPackage and NetCDF files.

## Open Directly in GitHub (GitHub Pages)

1. Open your repository on GitHub: **Settings → Pages**.
2. Under **Build and deployment**, choose:
   - **Source**: `Deploy from a branch`
   - **Branch**: `main`
   - **Folder**: `/docs`
3. Click **Save**. After ~1 minute, the live demo will open at:
   `https://aftekin.github.io/Arabian-Gulf-Project/`

*(If you ever update `cmems_mod_50frame.nc`, `coastline.gpkg`, or `gulf_facilities.gpkg`, re-run `python scripts/export_web_data.py` to refresh `docs/data/`.)*

## Features (Demo 1)

- **Base Map**: Switch between OpenStreetMap (default), Google Maps, Google Satellite, and Esri Satellite, with a metric scale bar at the bottom.
- **Coastline (`Areas Lines Points/coastline.gpkg`)**: Toggleable Gulf coastline overlay.
- **Lat/Lon Grid**: Toggleable latitude/longitude graticule with degree labels.
- **Facilities (`Areas Lines Points/gulf_facilities.gpkg`)**: Toggleable facility markers with country filtering and click popups (name, country, production, products, coordinates).
- **CMEMS-MOD Variables (`Calculation Data/cmems_mod_50frame.nc`)**: Single-variable selector so each variable is viewed separately with sharp grid cells:
  - `None` (base map, coastline, and facilities only)
  - `Currents` (`uo` + `vo` speed heatmap & magnitude-proportional directional arrows)
  - `Temperature` (`thetao`, °C)
  - `Salinity` (`so`, ppm)
  - `Sea Surface Height` (`zos`, m)
  - Individual velocity components (`uo`, `vo`)
- **Time Control**: Step through any of the `50` hourly frames or view the `50`-frame mean.
- **Oil Spill Tracking (Separate Module)**: Hidden when the map opens; click **Start Spill Tracking** in the sidebar to simulate hourly drift (`Spill = Current + 0.03 × Wind`) using `cmems_mod_50frame.nc` and `cmems_obs_50frame.nc` (ported from `Python/spill_tracker.py`) and view the trajectory and hourly positions directly on the website.

## Project Structure

- `docs/` — Static Leaflet web app (`index.html`, `.nojekyll`, `data/`) for GitHub Pages
- `scripts/export_web_data.py` — Exports lightweight JSON/GeoJSON data from local `.gpkg`/`.nc` into `docs/data/`
- `app.py` — Streamlit + Folium interactive map application
- `requirements.txt` — Python dependencies
- `Areas Lines Points/` — Gulf vector layers (`coastline.gpkg`, `gulf_facilities.gpkg`, etc.)
- `Calculation Data/cmems_mod_50frame.nc` — 50-frame CMEMS-MOD surface dataset (`~11.2 MiB`, GitHub-safe)
- `Python/` — Exploratory Jupyter notebooks (`gulf_analysis.ipynb`, `gulf2.ipynb`, educational notebooks)
- `Literature/` — Reference papers (PDFs)
- `Country Files/` — Per-country clipped polygons and 12/24 NM coastal zones

> **Note on large raw files:** Files larger than GitHub's `100 MiB` limit (such as the full month `cmems_mod_glo_phy_anfc_*.nc` file and `Geofabric Raw Data/*.osm.pbf`) are excluded via `.gitignore`.

## How to Run Locally (Streamlit)

1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. Start the demo:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal (usually `http://localhost:8501`).
