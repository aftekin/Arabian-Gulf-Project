import base64
import html
import io
import math
from pathlib import Path
import warnings

import folium
from folium.plugins import MousePosition
import geopandas as gpd
import h5py
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
COASTLINE_PATH = BASE_DIR / "Areas Lines Points" / "coastline.gpkg"
FACILITIES_PATH = BASE_DIR / "Areas Lines Points" / "gulf_facilities.gpkg"
CMEMS_MOD_PATH = BASE_DIR / "Calculation Data" / "cmems_mod_50frame.nc"
CMEMS_WIND_PATH = BASE_DIR / "Calculation Data" / "cmems_obs_50frame.nc"

BASEMAPS = {
    "OpenStreetMap": {
        "tiles": "OpenStreetMap",
        "attr": "OpenStreetMap",
    },
    "Google Maps": {
        "tiles": "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
        "attr": "Google",
    },
    "Google Satellite": {
        "tiles": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "attr": "Google",
    },
    "Esri Satellite": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri",
    },
}

VARIABLE_OPTIONS = {
    "None (Base map, coastline & facilities only)": None,
    "Currents (Speed & Direction: uo + vo)": "currents",
    "Temperature (thetao)": "thetao",
    "Salinity (so)": "so",
    "Sea Surface Height (zos)": "zos",
    "Eastward Velocity (uo)": "uo",
    "Northward Velocity (vo)": "vo",
}

VARIABLE_META = {
    "currents": {
        "label": "Surface Current Speed",
        "units": "m/s",
        "cmap": "turbo",
    },
    "thetao": {
        "label": "Sea Surface Temperature (thetao)",
        "units": "°C",
        "cmap": "turbo",
    },
    "so": {
        "label": "Sea Surface Salinity (so)",
        "units": "ppm",
        "cmap": "viridis",
    },
    "zos": {
        "label": "Sea Surface Height (zos)",
        "units": "m",
        "cmap": "RdBu_r",
    },
    "uo": {
        "label": "Eastward Current Velocity (uo)",
        "units": "m/s",
        "cmap": "coolwarm",
    },
    "vo": {
        "label": "Northward Current Velocity (vo)",
        "units": "m/s",
        "cmap": "coolwarm",
    },
}


@st.cache_data(show_spinner=False)
def load_coastline_geojson(path_str: str) -> str:
    """Load coastline GeoPackage and simplify slightly for responsive web rendering."""
    gdf = gpd.read_file(path_str)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.simplify(0.0005, preserve_topology=True)
    return gdf.to_json()


@st.cache_data(show_spinner=False)
def load_facilities(path_str: str) -> pd.DataFrame:
    """Load facility points and metadata from GeoPackage."""
    gdf = gpd.read_file(path_str)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    df = gdf.drop(columns="geometry").copy()
    df["lon"] = gdf.geometry.x
    df["lat"] = gdf.geometry.y
    return df


@st.cache_data(show_spinner=False)
def load_cmems_grid(path_str: str) -> dict:
    """Read coordinate axes and timestamps from the CMEMS-MOD NetCDF4 file."""
    with h5py.File(path_str, "r") as f:
        lat = f["latitude"][:].astype(np.float64)
        lon = f["longitude"][:].astype(np.float64)
        hours = f["time"][:].astype(np.float64)
        depth = float(f["depth"][0]) if "depth" in f else 0.494
    timestamps = pd.Timestamp("1950-01-01") + pd.to_timedelta(hours, unit="h")
    return {
        "lat": lat,
        "lon": lon,
        "timestamps": [ts.strftime("%Y-%m-%d %H:%M UTC") for ts in timestamps],
        "depth": depth,
    }


def _clean_field(arr: np.ndarray) -> np.ndarray:
    """Mask NetCDF fill values (e.g., 9.96921e+36) as NaN."""
    out = arr.astype(np.float32, copy=True)
    out[(~np.isfinite(out)) | (np.abs(out) > 1e20)] = np.nan
    return out


@st.cache_data(show_spinner=False)
def load_cmems_field(
    path_str: str,
    var_key: str,
    time_mode: str,
    frame_idx: int,
) -> dict:
    """Load a single CMEMS-MOD variable (or current speed + uo/vo) for one frame or mean."""
    with h5py.File(path_str, "r") as f:
        if var_key == "currents":
            if time_mode == "50-Frame Mean":
                uo = _clean_field(f["uo"][:, 0, :, :])
                vo = _clean_field(f["vo"][:, 0, :, :])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    uo_2d = np.nanmean(uo, axis=0)
                    vo_2d = np.nanmean(vo, axis=0)
            else:
                uo_2d = _clean_field(f["uo"][frame_idx, 0, :, :])
                vo_2d = _clean_field(f["vo"][frame_idx, 0, :, :])
            field = np.hypot(uo_2d, vo_2d)
            return {"field": field, "uo": uo_2d, "vo": vo_2d}

        if time_mode == "50-Frame Mean":
            cube = _clean_field(f[var_key][:, 0, :, :])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                field = np.nanmean(cube, axis=0)
        else:
            field = _clean_field(f[var_key][frame_idx, 0, :, :])
        return {"field": field, "uo": None, "vo": None}


@st.cache_data(show_spinner=False)
def load_wind_cube(path_str: str) -> dict:
    """Load and decode 50-frame wind velocity fields from cmems_obs_50frame.nc."""
    with h5py.File(path_str, "r") as f:
        w_lat = f["latitude"][:].astype(np.float64)
        w_lon = f["longitude"][:].astype(np.float64)

        def decode_var(ds) -> np.ndarray:
            raw = ds[:]
            sf = float(ds.attrs.get("scale_factor", [1.0])[0])
            ao = float(ds.attrs.get("add_offset", [0.0])[0])
            fv = ds.attrs.get("_FillValue", [None])[0]
            arr = raw.astype(np.float32)
            if fv is not None:
                arr[raw == fv] = np.nan
            return arr * sf + ao

        return {
            "lat": w_lat,
            "lon": w_lon,
            "wu": decode_var(f["eastward_wind"]),
            "wv": decode_var(f["northward_wind"]),
        }


def run_spill_tracker(
    current_path: str,
    wind_path: str,
    start_name: str,
    start_lat: float,
    start_lon: float,
    start_frame: int = 0,
    wind_drift_factor: float = 0.03,
) -> tuple:
    """
    Track an oil spill hour-by-hour using Python/spill_tracker.py physics:
        Spill Velocity = Current Velocity (uo, vo) + wind_drift_factor * Wind Velocity
    Returns (trajectory_df, stop_reason).
    """
    with h5py.File(current_path, "r") as fc:
        c_lat = fc["latitude"][:].astype(np.float64)
        c_lon = fc["longitude"][:].astype(np.float64)
        hours = fc["time"][:].astype(np.float64)
        uo = _clean_field(fc["uo"][:, 0, :, :])
        vo = _clean_field(fc["vo"][:, 0, :, :])

    timestamps = pd.Timestamp("1950-01-01") + pd.to_timedelta(hours, unit="h")
    wind = load_wind_cube(wind_path)

    lat = float(start_lat)
    lon = float(start_lon)
    dt = 3600
    cumulative_dist = 0.0
    stop_reason = "Completed all available frames"

    trajectory = [
        {
            "hour": 0,
            "time": timestamps[start_frame].strftime("%Y-%m-%d %H:%M:%S"),
            "latitude": lat,
            "longitude": lon,
            "speed_ms": 0.0,
            "direction_deg": 0.0,
            "cumulative_distance_km": 0.0,
            "location_name": start_name,
        }
    ]

    for step_idx, t_idx in enumerate(range(start_frame, len(timestamps) - 1)):
        ci = int(np.argmin(np.abs(c_lat - lat)))
        cj = int(np.argmin(np.abs(c_lon - lon)))
        wi = int(np.argmin(np.abs(wind["lat"] - lat)))
        wj = int(np.argmin(np.abs(wind["lon"] - lon)))

        cur_u = float(uo[t_idx, ci, cj])
        cur_v = float(vo[t_idx, ci, cj])
        wind_u = float(wind["wu"][t_idx, wi, wj])
        wind_v = float(wind["wv"][t_idx, wi, wj])

        if any(math.isnan(v) for v in (cur_u, cur_v, wind_u, wind_v)):
            stop_reason = (
                f"Stopped at hour {step_idx + 1} ({lat:.4f}°N, {lon:.4f}°E): "
                "particle hit land or left ocean domain"
            )
            break

        spill_u = cur_u + wind_drift_factor * wind_u
        spill_v = cur_v + wind_drift_factor * wind_v
        speed = math.hypot(spill_u, spill_v)
        direction = math.degrees(math.atan2(spill_u, spill_v)) % 360.0

        d_lat = (spill_v * dt) / 110540.0
        d_lon = (spill_u * dt) / (111320.0 * math.cos(math.radians(lat)))
        lat += d_lat
        lon += d_lon

        cumulative_dist += speed * dt / 1000.0
        trajectory.append(
            {
                "hour": step_idx + 1,
                "time": timestamps[t_idx + 1].strftime("%Y-%m-%d %H:%M:%S"),
                "latitude": lat,
                "longitude": lon,
                "speed_ms": round(speed, 4),
                "direction_deg": round(direction, 1),
                "cumulative_distance_km": round(cumulative_dist, 2),
                "location_name": start_name,
            }
        )

    return pd.DataFrame(trajectory), stop_reason


def _lat_to_mercator_y(lat_deg: np.ndarray) -> np.ndarray:
    rad = np.radians(np.clip(lat_deg, -85.0, 85.0))
    return np.log(np.tan(np.pi / 4.0 + rad / 2.0))


def _mercator_y_to_lat(y: np.ndarray) -> np.ndarray:
    return np.degrees(2.0 * np.arctan(np.exp(y)) - np.pi / 2.0)


def render_mercator_overlay(
    field: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    cmap_name: str,
    vmin: float,
    vmax: float,
    opacity: float,
) -> tuple:
    """
    Rasterize a regular lat/lon grid into an RGBA PNG aligned with Web Mercator.
    Returns (data_uri, [[south, west], [north, east]]).
    """
    dlat = float(np.median(np.diff(lat)))
    dlon = float(np.median(np.diff(lon)))
    south = float(lat[0]) - dlat / 2.0
    north = float(lat[-1]) + dlat / 2.0
    west = float(lon[0]) - dlon / 2.0
    east = float(lon[-1]) + dlon / 2.0

    # Upsample 8x along a uniform Web Mercator y-axis using exact cell boundaries
    # so coastal cells stay sharp and match Leaflet's Mercator tile projection.
    out_h = len(lat) * 8
    out_w = len(lon) * 8
    y_north = float(_lat_to_mercator_y(np.array([north]))[0])
    y_south = float(_lat_to_mercator_y(np.array([south]))[0])
    frac_y = (np.arange(out_h) + 0.5) / out_h
    y_grid = y_north + (y_south - y_north) * frac_y
    lat_merc = _mercator_y_to_lat(y_grid)
    frac_x = (np.arange(out_w) + 0.5) / out_w
    lon_grid = west + (east - west) * frac_x

    lat_idx = np.clip(np.floor((lat_merc - south) / dlat).astype(int), 0, len(lat) - 1)
    lon_idx = np.clip(np.floor((lon_grid - west) / dlon).astype(int), 0, len(lon) - 1)
    sampled = field[np.ix_(lat_idx, lon_idx)]

    valid = np.isfinite(sampled)
    span = max(vmax - vmin, 1e-9)
    normed = np.clip((np.where(valid, sampled, vmin) - vmin) / span, 0.0, 1.0)

    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    rgba = (cmap(normed) * 255).astype(np.uint8)
    alpha_val = int(np.clip(opacity, 0.0, 1.0) * 255)
    rgba[:, :, 3] = np.where(valid, alpha_val, 0)

    img = Image.fromarray(rgba)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", [[south, west], [north, east]]


def render_colorbar_png(cmap_name: str, vmin: float, vmax: float, label: str) -> bytes:
    """Create a horizontal colorbar PNG matching the map overlay."""
    fig, ax = plt.subplots(figsize=(7.5, 0.7), dpi=150)
    fig.subplots_adjust(bottom=0.52, top=0.88, left=0.04, right=0.96)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cb = matplotlib.colorbar.ColorbarBase(
        ax,
        cmap=matplotlib.colormaps.get_cmap(cmap_name),
        norm=norm,
        orientation="horizontal",
    )
    cb.set_label(label, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=False, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def add_current_arrows(
    m: folium.Map,
    lat: np.ndarray,
    lon: np.ndarray,
    uo: np.ndarray,
    vo: np.ndarray,
    stride: int = 3,
) -> None:
    """Add directional SVG vector arrows scaled proportionally to current magnitude."""
    fg = folium.FeatureGroup(name="Current Direction Arrows")
    speeds = np.hypot(uo[::stride, ::stride], vo[::stride, ::stride])
    valid_speeds = speeds[np.isfinite(speeds)]
    max_speed = max(float(np.max(valid_speeds)) if valid_speeds.size else 0.05, 0.05)

    for i in range(0, len(lat), stride):
        for j in range(0, len(lon), stride):
            u = float(uo[i, j])
            v = float(vo[i, j])
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            speed = float(np.hypot(u, v))
            if speed < 1e-4:
                continue
            # Oceanographic angle: 0° = North (up), clockwise = East
            bearing_deg = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
            ratio = min(1.0, speed / max_speed)
            len_px = int(round(9 + 29 * ratio))
            head_w = 14
            head_y = min(8, max(4, int(round(len_px * 0.35))))
            svg = (
                f'<svg width="{head_w}" height="{len_px}" viewBox="0 0 {head_w} {len_px}" '
                f'style="transform: rotate({bearing_deg:.1f}deg); transform-origin: center center; display:block;">'
                f'<line x1="7" y1="{len_px - 1}" x2="7" y2="{head_y - 1}" '
                f'stroke="#ffffff" stroke-width="3.6" stroke-linecap="round"/>'
                f'<line x1="7" y1="{len_px - 1}" x2="7" y2="{head_y - 1}" '
                f'stroke="#0f172a" stroke-width="1.8" stroke-linecap="round"/>'
                f'<polygon points="7,1 2,{head_y} 12,{head_y}" '
                f'fill="#0f172a" stroke="#ffffff" stroke-width="0.9"/>'
                "</svg>"
            )
            tooltip = (
                f"Speed: {speed:.3f} m/s | Dir: {bearing_deg:.0f}° "
                f"(uo={u:.3f}, vo={v:.3f})"
            )
            folium.Marker(
                location=[float(lat[i]), float(lon[j])],
                icon=folium.DivIcon(
                    icon_size=(head_w, len_px),
                    icon_anchor=(head_w // 2, len_px // 2),
                    html=svg,
                ),
                tooltip=tooltip,
            ).add_to(fg)
    fg.add_to(m)


def add_latlon_grid(m: folium.Map, dark_mode: bool = False) -> None:
    """Draw a 1-degree latitude/longitude graticule with degree labels."""
    fg = folium.FeatureGroup(name="Lat/Lon Grid")
    color = "rgba(248, 250, 252, 0.45)" if dark_mode else "rgba(15, 23, 42, 0.32)"
    label_style = (
        "font-size:11px;font-weight:600;color:#f8fafc;background:rgba(15,23,42,0.72);"
        if dark_mode
        else "font-size:11px;font-weight:600;color:#0f172a;background:rgba(255,255,255,0.82);"
    ) + "padding:1px 4px;border-radius:3px;white-space:nowrap;"

    for lat_val in range(21, 34):
        folium.PolyLine(
            locations=[[lat_val, 44.0], [lat_val, 60.0]],
            color=color,
            weight=1,
            dash_array="4 4",
        ).add_to(fg)
        if 22 <= lat_val <= 32:
            folium.Marker(
                location=[lat_val, 47.1],
                icon=folium.DivIcon(
                    html=f"<span style='{label_style}'>{lat_val}°N</span>"
                ),
            ).add_to(fg)

    for lon_val in range(44, 61):
        folium.PolyLine(
            locations=[[21.0, lon_val], [33.0, lon_val]],
            color=color,
            weight=1,
            dash_array="4 4",
        ).add_to(fg)
        if 46 <= lon_val <= 58:
            folium.Marker(
                location=[23.2, lon_val],
                icon=folium.DivIcon(
                    html=f"<span style='{label_style}'>{lon_val}°E</span>"
                ),
            ).add_to(fg)

    fg.add_to(m)


def add_spill_trajectory(m: folium.Map, spill_df: pd.DataFrame) -> None:
    """Overlay the simulated oil spill trajectory when triggered by the user."""
    if spill_df is None or spill_df.empty:
        return

    fg = folium.FeatureGroup(name="Oil Spill Trajectory")
    coords = spill_df[["latitude", "longitude"]].values.tolist()
    if len(coords) > 1:
        folium.PolyLine(
            locations=coords,
            color="#f97316",
            weight=3.5,
            opacity=0.95,
            tooltip=f"Oil Spill Trajectory ({spill_df.iloc[0]['location_name']})",
        ).add_to(fg)

    for idx, row in spill_df.iterrows():
        is_start = idx == 0
        is_end = idx == len(spill_df) - 1
        if is_start:
            color, fill_color, radius = "#14532d", "#22c55e", 7
            label = "START"
        elif is_end:
            color, fill_color, radius = "#7c2d12", "#ea580c", 7
            label = "END"
        else:
            color, fill_color, radius = "#9a3412", "#fb923c", 3.5
            label = f"Hour {int(row['hour'])}"

        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12px;min-width:190px;'>"
            f"<b>{html.escape(str(row['location_name']))} — {label}</b><br>"
            f"<b>Time:</b> {html.escape(str(row['time']))}<br>"
            f"<b>Position:</b> {row['latitude']:.4f}°N, {row['longitude']:.4f}°E<br>"
            f"<b>Speed:</b> {row['speed_ms']:.4f} m/s<br>"
            f"<b>Direction:</b> {row['direction_deg']:.1f}°<br>"
            f"<b>Distance:</b> {row['cumulative_distance_km']:.2f} km"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=radius,
            color=color,
            weight=1.5,
            fill=True,
            fill_color=fill_color,
            fill_opacity=0.95,
            tooltip=f"{label} | {row['time']} | {row['cumulative_distance_km']:.2f} km",
            popup=folium.Popup(popup_html, max_width=260),
        ).add_to(fg)

    fg.add_to(m)


def build_map(
    basemap_name: str,
    show_coastline: bool,
    coastline_geojson: str,
    show_facilities: bool,
    facilities_df: pd.DataFrame,
    show_grid: bool,
    var_key: str,
    field_data: dict,
    grid: dict,
    opacity: float,
    show_arrows: bool,
    vmin: float,
    vmax: float,
    spill_df: pd.DataFrame = None,
) -> folium.Map:
    """Assemble the interactive Folium map with the selected layers."""
    bm = BASEMAPS[basemap_name]
    dark_mode = "Satellite" in basemap_name
    m = folium.Map(
        location=[27.0, 51.8],
        zoom_start=6,
        tiles=bm["tiles"],
        attr=bm["attr"],
        control_scale=True,
    )
    MousePosition(
        position="bottomright",
        separator=" | ",
        num_digits=3,
        prefix="Lat / Lon:",
    ).add_to(m)

    if var_key is not None and field_data is not None:
        meta = VARIABLE_META[var_key]
        data_uri, bounds = render_mercator_overlay(
            field=field_data["field"],
            lat=grid["lat"],
            lon=grid["lon"],
            cmap_name=meta["cmap"],
            vmin=vmin,
            vmax=vmax,
            opacity=opacity,
        )
        folium.raster_layers.ImageOverlay(
            name=meta["label"],
            image=data_uri,
            bounds=bounds,
            opacity=1.0,
            pixelated=True,
            interactive=False,
            zindex=2,
        ).add_to(m)

        if var_key == "currents" and show_arrows and field_data["uo"] is not None:
            add_current_arrows(
                m,
                lat=grid["lat"],
                lon=grid["lon"],
                uo=field_data["uo"],
                vo=field_data["vo"],
                stride=3,
            )

    if show_grid:
        add_latlon_grid(m, dark_mode=dark_mode)

    if show_coastline:
        line_color = "#f8fafc" if dark_mode else "#1e293b"
        folium.GeoJson(
            coastline_geojson,
            name="Coastline",
            style_function=lambda _: {
                "color": line_color,
                "weight": 1.4,
                "opacity": 0.9,
            },
        ).add_to(m)

    if show_facilities and not facilities_df.empty:
        fac_group = folium.FeatureGroup(name="Gulf Facilities")
        for _, row in facilities_df.iterrows():
            popup_html = (
                f"<div style='font-family:sans-serif;font-size:12px;min-width:210px;'>"
                f"<b>{html.escape(str(row['Name']))}</b><br>"
                f"<b>Country:</b> {html.escape(str(row['Country']))}<br>"
                f"<b>Production:</b> {html.escape(str(row['Production']))}<br>"
                f"<b>Products:</b> {html.escape(str(row['Products']))}<br>"
                f"<b>Coords:</b> {row['lat']:.3f}°N, {row['lon']:.3f}°E"
                f"</div>"
            )
            folium.CircleMarker(
                location=[float(row["lat"]), float(row["lon"])],
                radius=5.5,
                color="#991b1b",
                weight=1.5,
                fill=True,
                fill_color="#ef4444",
                fill_opacity=0.9,
                tooltip=f"{row['Name']} ({row['Country']})",
                popup=folium.Popup(popup_html, max_width=280),
            ).add_to(fac_group)
        fac_group.add_to(m)

    if spill_df is not None and not spill_df.empty:
        add_spill_trajectory(m, spill_df)

    return m


def main() -> None:
    st.set_page_config(
        page_title="Gulf Marine Demo — CMEMS-MOD",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Gulf Marine & Coastal Facilities Demo")
    st.caption(
        "Interactive demo displaying Base Map, Coastline, Gulf Facilities, and individual "
        "CMEMS-MOD surface ocean variables (50 hourly frames: 2026-11-01 to 2026-11-03 UTC)."
    )

    missing = [
        p
        for p in (COASTLINE_PATH, FACILITIES_PATH, CMEMS_MOD_PATH, CMEMS_WIND_PATH)
        if not p.exists()
    ]
    if missing:
        st.error(
            "Missing required data file(s):\n" + "\n".join(f"- `{p}`" for p in missing)
        )
        st.stop()

    if "spill_df" not in st.session_state:
        st.session_state.spill_df = None
        st.session_state.spill_note = ""

    coastline_geojson = load_coastline_geojson(str(COASTLINE_PATH))
    facilities_df = load_facilities(str(FACILITIES_PATH))
    grid = load_cmems_grid(str(CMEMS_MOD_PATH))

    with st.sidebar:
        st.header("Map Layers")
        basemap_name = st.selectbox("Base Map", list(BASEMAPS.keys()), index=0)
        show_coastline = st.checkbox("Show Coastline", value=True)
        show_facilities = st.checkbox("Show Facilities", value=True)
        show_grid = st.checkbox("Show Lat/Lon Grid", value=True)

        if show_facilities:
            countries = sorted(facilities_df["Country"].unique().tolist())
            selected_countries = st.multiselect(
                "Filter Facilities by Country",
                options=countries,
                default=countries,
            )
            filtered_facilities = facilities_df[
                facilities_df["Country"].isin(selected_countries)
            ]
        else:
            filtered_facilities = facilities_df.iloc[0:0]

        st.divider()
        st.header("CMEMS-MOD Variable")
        selected_label = st.radio(
            "Select one variable to display:",
            list(VARIABLE_OPTIONS.keys()),
            index=1,
        )
        var_key = VARIABLE_OPTIONS[selected_label]

        time_mode = "Single Hour"
        frame_idx = 0
        opacity = 0.78
        show_arrows = True

        if var_key is not None:
            st.divider()
            st.header("Time & Display")
            time_mode = st.radio(
                "Time Mode",
                ["Single Hour", "50-Frame Mean"],
                index=0,
                horizontal=True,
            )
            if time_mode == "Single Hour":
                frame_idx = st.slider(
                    "Frame (0–49)",
                    min_value=0,
                    max_value=len(grid["timestamps"]) - 1,
                    value=0,
                    step=1,
                )
                st.caption(f"Timestamp: **{grid['timestamps'][frame_idx]}**")
            else:
                st.caption("Showing mean across all **50 frames**")

            opacity = st.slider("Variable Opacity", 0.20, 1.00, 0.78, 0.05)
            if var_key == "currents":
                show_arrows = st.checkbox("Show Current Direction Arrows", value=True)

        st.divider()
        st.header("Oil Spill Tracking")
        st.caption("Separate module (`Spill = Current + 0.03 * Wind`). Hidden until started.")
        spill_name = st.text_input("Location Name", value="Dubai_Coast")
        sp_col1, sp_col2 = st.columns(2)
        spill_lat = sp_col1.number_input(
            "Start Lat (°N)", min_value=23.0, max_value=31.0, value=25.77, step=0.05, format="%.4f"
        )
        spill_lon = sp_col2.number_input(
            "Start Lon (°E)", min_value=47.0, max_value=57.0, value=55.59, step=0.05, format="%.4f"
        )
        spill_start_frame = st.slider(
            "Start Frame (0–48)",
            min_value=0,
            max_value=len(grid["timestamps"]) - 2,
            value=0,
            step=1,
        )
        wind_drift = st.number_input(
            "Wind Drift Factor", min_value=0.0, max_value=0.20, value=0.03, step=0.005, format="%.3f"
        )
        btn_col1, btn_col2 = st.columns(2)
        if btn_col1.button("Start Spill Tracking", type="primary", use_container_width=True):
            df_spill, note = run_spill_tracker(
                str(CMEMS_MOD_PATH),
                str(CMEMS_WIND_PATH),
                spill_name.strip() or "Spill_Point",
                spill_lat,
                spill_lon,
                start_frame=spill_start_frame,
                wind_drift_factor=wind_drift,
            )
            st.session_state.spill_df = df_spill
            st.session_state.spill_note = note
        if st.session_state.spill_df is not None:
            if btn_col2.button("Clear Spill", use_container_width=True):
                st.session_state.spill_df = None
                st.session_state.spill_note = ""

    field_data = None
    vmin = vmax = 0.0
    if var_key is not None:
        field_data = load_cmems_field(str(CMEMS_MOD_PATH), var_key, time_mode, frame_idx)
        valid_vals = field_data["field"][np.isfinite(field_data["field"])]
        if valid_vals.size > 0:
            if var_key in ("zos", "uo", "vo"):
                abs_max = float(np.nanpercentile(np.abs(valid_vals), 99))
                abs_max = max(abs_max, 0.05)
                vmin, vmax = -abs_max, abs_max
            else:
                vmin = float(np.nanmin(valid_vals))
                vmax = float(np.nanmax(valid_vals))
                if np.isclose(vmin, vmax):
                    vmax = vmin + 1e-3

    # Summary bar above map
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Active Variable",
        VARIABLE_META[var_key]["label"].split("(")[0].strip() if var_key else "None",
    )
    c2.metric(
        "Time",
        grid["timestamps"][frame_idx].replace(" UTC", "")
        if (var_key and time_mode == "Single Hour")
        else ("50-Frame Mean" if var_key else "—"),
    )
    if var_key and field_data is not None:
        valid_vals = field_data["field"][np.isfinite(field_data["field"])]
        units = VARIABLE_META[var_key]["units"]
        c3.metric(
            f"Range ({units})",
            f"{float(np.min(valid_vals)):.2f} – {float(np.max(valid_vals)):.2f}",
        )
    else:
        c3.metric("Depth", f"{grid['depth']:.2f} m")
    c4.metric("Facilities Shown", f"{len(filtered_facilities)} / {len(facilities_df)}")

    fmap = build_map(
        basemap_name=basemap_name,
        show_coastline=show_coastline,
        coastline_geojson=coastline_geojson,
        show_facilities=show_facilities,
        facilities_df=filtered_facilities,
        show_grid=show_grid,
        var_key=var_key,
        field_data=field_data,
        grid=grid,
        opacity=opacity,
        show_arrows=show_arrows,
        vmin=vmin,
        vmax=vmax,
        spill_df=st.session_state.spill_df,
    )

    components.html(fmap._repr_html_(), height=630, scrolling=False)

    if var_key is not None:
        meta = VARIABLE_META[var_key]
        cb_png = render_colorbar_png(
            meta["cmap"],
            vmin,
            vmax,
            f"{meta['label']} [{meta['units']}]",
        )
        _, mid_col, _ = st.columns([1, 3, 1])
        with mid_col:
            st.image(cb_png, width="stretch")

    if st.session_state.spill_df is not None and not st.session_state.spill_df.empty:
        sdf = st.session_state.spill_df
        st.subheader(f"Oil Spill Trajectory — {sdf.iloc[0]['location_name']}")
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Hours Tracked", int(sdf.iloc[-1]["hour"]))
        sc2.metric("Total Distance", f"{sdf.iloc[-1]['cumulative_distance_km']:.2f} km")
        sc3.metric(
            "Final Position",
            f"{sdf.iloc[-1]['latitude']:.4f}°N, {sdf.iloc[-1]['longitude']:.4f}°E",
        )
        avg_spd = float(sdf["speed_ms"].iloc[1:].mean()) if len(sdf) > 1 else 0.0
        sc4.metric("Avg Drift Speed", f"{avg_spd:.3f} m/s")
        st.caption(st.session_state.spill_note)
        st.dataframe(sdf.drop(columns=["location_name"]), width="stretch")


if __name__ == "__main__":
    main()
