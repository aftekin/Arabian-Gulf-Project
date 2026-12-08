"""Export lightweight static JSON/GeoJSON files into docs/data/ for GitHub Pages."""

import json
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
COASTLINE_PATH = BASE_DIR / "Areas Lines Points" / "coastline.gpkg"
FACILITIES_PATH = BASE_DIR / "Areas Lines Points" / "gulf_facilities.gpkg"
CMEMS_MOD_PATH = BASE_DIR / "Calculation Data" / "cmems_mod_50frame.nc"
CMEMS_WIND_PATH = BASE_DIR / "Calculation Data" / "cmems_obs_50frame.nc"
OUT_DIR = BASE_DIR / "docs" / "data"


def export_coastline() -> None:
    gdf = gpd.read_file(COASTLINE_PATH)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[["Id", "Type", "geometry"]].copy()
    gdf["geometry"] = gdf.geometry.simplify(0.0005, preserve_topology=True)
    out_path = OUT_DIR / "coastline.geojson"
    out_path.write_text(gdf.to_json(), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def export_facilities() -> None:
    gdf = gpd.read_file(FACILITIES_PATH)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    records = []
    for _, row in gdf.iterrows():
        records.append(
            {
                "name": str(row["Name"]),
                "country": str(row["Country"]),
                "production": str(row["Production"]),
                "products": str(row["Products"]),
                "lat": round(float(row.geometry.y), 5),
                "lon": round(float(row.geometry.x), 5),
            }
        )
    out_path = OUT_DIR / "facilities.json"
    out_path.write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def export_cmems_mod() -> None:
    with h5py.File(CMEMS_MOD_PATH, "r") as f:
        lat = [round(float(x), 6) for x in f["latitude"][:]]
        lon = [round(float(x), 6) for x in f["longitude"][:]]
        hours = f["time"][:].astype(np.float64)
        timestamps = [
            (pd.Timestamp("1950-01-01") + pd.to_timedelta(float(h), unit="h")).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            for h in hours
        ]
        depth = round(float(f["depth"][0]), 3) if "depth" in f else 0.494

        # Use thetao frame 0 to identify ocean grid cells (all CMEMS-MOD vars share mask)
        ref = f["thetao"][0, 0, :, :].astype(np.float32)
        ocean_mask = np.isfinite(ref) & (np.abs(ref) < 1e20)
        ocean_rows, ocean_cols = np.where(ocean_mask)

        grid_meta = {
            "lat": lat,
            "lon": lon,
            "n_lat": len(lat),
            "n_lon": len(lon),
            "depth_m": depth,
            "timestamps": timestamps,
            "ocean_rows": ocean_rows.tolist(),
            "ocean_cols": ocean_cols.tolist(),
        }
        grid_path = OUT_DIR / "grid.json"
        grid_path.write_text(json.dumps(grid_meta, separators=(",", ":")), encoding="utf-8")
        print(
            f"Wrote {grid_path} ({grid_path.stat().st_size / 1024:.1f} KB, "
            f"{len(ocean_rows)} ocean cells)"
        )

        var_specs = {
            "thetao": 2,
            "so": 2,
            "zos": 3,
            "uo": 3,
            "vo": 3,
        }
        for var_name, decimals in var_specs.items():
            cube = f[var_name][:, 0, :, :].astype(np.float32)
            cube[(~np.isfinite(cube)) | (np.abs(cube) > 1e20)] = np.nan
            frames = []
            all_vals = []
            for t in range(cube.shape[0]):
                vals = cube[t, ocean_rows, ocean_cols]
                frame_list = [
                    None if np.isnan(v) else round(float(v), decimals) for v in vals
                ]
                frames.append(frame_list)
                valid_v = vals[np.isfinite(vals)]
                if valid_v.size:
                    all_vals.append(valid_v)

            flat = np.concatenate(all_vals)
            mean_vals = np.nanmean(cube[:, ocean_rows, ocean_cols], axis=0)
            mean_list = [
                None if not np.isfinite(v) else round(float(v), decimals)
                for v in mean_vals
            ]
            payload = {
                "var": var_name,
                "min": round(float(np.min(flat)), decimals),
                "max": round(float(np.max(flat)), decimals),
                "mean": mean_list,
                "frames": frames,
            }
            out_path = OUT_DIR / f"{var_name}.json"
            out_path.write_text(
                json.dumps(payload, separators=(",", ":")), encoding="utf-8"
            )
            print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def export_wind() -> None:
    """Export 50-frame wind (eastward_wind, northward_wind) from cmems_obs_50frame.nc."""
    with h5py.File(CMEMS_WIND_PATH, "r") as f:
        lat = [round(float(x), 6) for x in f["latitude"][:]]
        lon = [round(float(x), 6) for x in f["longitude"][:]]

        def decode_var(ds) -> np.ndarray:
            raw = ds[:]
            sf = float(ds.attrs.get("scale_factor", [1.0])[0])
            ao = float(ds.attrs.get("add_offset", [0.0])[0])
            fv = ds.attrs.get("_FillValue", [None])[0]
            arr = raw.astype(np.float32)
            if fv is not None:
                arr[raw == fv] = np.nan
            return arr * sf + ao

        wu = decode_var(f["eastward_wind"])
        wv = decode_var(f["northward_wind"])

    def pack_frames(arr: np.ndarray) -> list:
        frames = []
        for t in range(arr.shape[0]):
            flat = arr[t].ravel()
            frames.append([None if not np.isfinite(v) else round(float(v), 2) for v in flat])
        return frames

    payload = {
        "lat": lat,
        "lon": lon,
        "n_lat": len(lat),
        "n_lon": len(lon),
        "wu_frames": pack_frames(wu),
        "wv_frames": pack_frames(wv),
    }
    out_path = OUT_DIR / "wind.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_coastline()
    export_facilities()
    export_cmems_mod()
    export_wind()


if __name__ == "__main__":
    main()
