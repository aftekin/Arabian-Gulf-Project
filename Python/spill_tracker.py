"""
Oil Spill Trajectory Tracker
Tracks spill movement hour-by-hour using:
    Spill Velocity = Current Velocity + 0.03 * Wind Velocity

Input: NetCDF files for ocean current and wind (hourly, from Copernicus)
Output: CSV files + shapefiles of spill trajectories for each starting location
"""

import xarray as xr
import numpy as np
import pandas as pd
import os
import math

# ============================================================
# CONFIGURATION - Edit these values
# ============================================================

# File paths
CURRENT_FILE = r"C:\risk_map\09-26_surface_water.nc"
WIND_FILE = r"C:\risk_map\09-26_wind.nc"
OUTPUT_DIR = r"C:\risk_map\trajectories"

# Simülasyonun başlamasını istediğin tarih ve saat (Format: 'YYYY-MM-DD HH:MM:SS')
# Verinin orijinal başlangıcından başlamak için None yapabilirsin.
# Örnek: "2023-10-15 12:00:00" (Yılı kendi verine göre düzenlemelisin)
START_TIME = "2026-10-17 12:00:00"

# Wind drift factor (standard: 0.03 = 3%)
WIND_DRIFT_FACTOR = 0.03

# Starting locations (Name, Latitude, Longitude)
STARTING_LOCATIONS = [
    ("Dubai_Coast", 25.77, 55.59),
]

# ============================================================
# LOAD DATA
# ============================================================

print("Loading datasets...")
current_ds = xr.open_dataset(CURRENT_FILE)
wind_ds = xr.open_dataset(WIND_FILE)

# Belirtilen başlangıç zamanına göre veriyi kes (Slicing)
if START_TIME:
    print(f"Veri {START_TIME} tarihinden itibaren kırpılıyor...")
    current_ds = current_ds.sel(time=slice(START_TIME, None))
    wind_ds = wind_ds.sel(time=slice(START_TIME, None))

# Detect coordinate names (could be 'latitude'/'longitude' or 'lat'/'lon')
lat_name = None
lon_name = None
for name in current_ds.coords:
    if name.lower() in ['latitude', 'lat']:
        lat_name = name
    if name.lower() in ['longitude', 'lon']:
        lon_name = name

if lat_name is None or lon_name is None:
    print("Available coordinates:", list(current_ds.coords))
    raise ValueError("Could not detect lat/lon coordinate names. Check the list above.")

print(f"Coordinate names: lat='{lat_name}', lon='{lon_name}'")
print(f"Time range: {current_ds.time.values[0]} to {current_ds.time.values[-1]}")
print(f"Total hourly steps: {len(current_ds.time)}")
print(f"Lat range: {float(current_ds[lat_name].min()):.2f} to {float(current_ds[lat_name].max()):.2f}")
print(f"Lon range: {float(current_ds[lon_name].min()):.2f} to {float(current_ds[lon_name].max()):.2f}")

# Check for extra dimensions (like depth) and select first level
extra_dims = [d for d in current_ds['uo'].dims if d not in ['time', lat_name, lon_name]]
if extra_dims:
    print(f"Extra dimensions found in current data: {extra_dims}")
    for dim in extra_dims:
        current_ds = current_ds.isel({dim: 0})
        print(f"  Selected first level of '{dim}'")

extra_dims_wind = [d for d in wind_ds['eastward_wind'].dims if d not in ['time', lat_name, lon_name]]
if extra_dims_wind:
    print(f"Extra dimensions found in wind data: {extra_dims_wind}")
    for dim in extra_dims_wind:
        wind_ds = wind_ds.isel({dim: 0})
        print(f"  Selected first level of '{dim}'")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# TRACKING FUNCTION
# ============================================================

def track_spill(name, start_lat, start_lon):
    """Track a single spill location hour by hour."""

    print(f"\nTracking spill from: {name} ({start_lat}, {start_lon})")

    lat = start_lat
    lon = start_lon
    dt = 3600  # 1 hour in seconds

    # Store trajectory
    trajectory = []
    trajectory.append({
        'hour': 0,
        'time': str(current_ds.time.values[0]),
        'latitude': lat,
        'longitude': lon,
        'speed_ms': 0.0,
        'direction_deg': 0.0,
        'cumulative_distance_km': 0.0
    })

    cumulative_dist = 0.0

    for i in range(len(current_ds.time) - 1):
        try:
            # Get current velocity at particle's current position and time
            cur_u = current_ds['uo'].isel(time=i).sel(
                {lat_name: lat, lon_name: lon}, method='nearest').values.item()
            cur_v = current_ds['vo'].isel(time=i).sel(
                {lat_name: lat, lon_name: lon}, method='nearest').values.item()

            # Get wind velocity at particle's current position and time
            wind_u = wind_ds['eastward_wind'].isel(time=i).sel(
                {lat_name: lat, lon_name: lon}, method='nearest').values.item()
            wind_v = wind_ds['northward_wind'].isel(time=i).sel(
                {lat_name: lat, lon_name: lon}, method='nearest').values.item()

            # Check for NaN values (particle left the data domain)
            if any(math.isnan(v) for v in [cur_u, cur_v, wind_u, wind_v]):
                print(f"  Hour {i + 1}: Particle left data domain at ({lat:.4f}, {lon:.4f}). Stopping.")
                break

            # Calculate spill velocity
            spill_u = cur_u + WIND_DRIFT_FACTOR * wind_u
            spill_v = cur_v + WIND_DRIFT_FACTOR * wind_v

            # Speed and direction
            speed = math.sqrt(spill_u ** 2 + spill_v ** 2)
            direction = math.degrees(math.atan2(spill_u, spill_v)) % 360

            # Move the particle (convert m/s to degrees)
            # 1 degree latitude ~ 110,540 m
            # 1 degree longitude ~ 111,320 * cos(lat) m
            d_lat = (spill_v * dt) / 110540.0
            d_lon = (spill_u * dt) / (111320.0 * math.cos(math.radians(lat)))

            lat += d_lat
            lon += d_lon

            # Distance traveled this step (in km)
            step_dist = speed * dt / 1000.0
            cumulative_dist += step_dist

            trajectory.append({
                'hour': i + 1,
                'time': str(current_ds.time.values[i + 1]),
                'latitude': lat,
                'longitude': lon,
                'speed_ms': round(speed, 4),
                'direction_deg': round(direction, 1),
                'cumulative_distance_km': round(cumulative_dist, 2)
            })

        except Exception as e:
            print(f"  Hour {i + 1}: Error - {e}. Stopping.")
            break

        # Progress update every 100 hours
        if (i + 1) % 100 == 0:
            print(f"  Hour {i + 1}/{len(current_ds.time) - 1} "
                  f"Position: ({lat:.4f}, {lon:.4f}), "
                  f"Total distance: {cumulative_dist:.1f} km")

    # Save trajectory to CSV
    df = pd.DataFrame(trajectory)
    csv_path = os.path.join(OUTPUT_DIR, f"trajectory_{name}.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")
    print(f"  Final position: ({lat:.4f}, {lon:.4f})")
    print(f"  Total distance: {cumulative_dist:.1f} km")

    return df


# ============================================================
# RUN TRACKING FOR ALL LOCATIONS
# ============================================================


print("\n" + "=" * 60)
print("STARTING SPILL TRAJECTORY TRACKING")
print("=" * 60)

all_trajectories = []

for name, lat, lon in STARTING_LOCATIONS:
    df = track_spill(name, lat, lon)
    df['location_name'] = name
    all_trajectories.append(df)

# Combine all trajectories into one CSV
combined = pd.concat(all_trajectories, ignore_index=True)
combined_path = os.path.join(OUTPUT_DIR, "all_trajectories.csv")
combined.to_csv(combined_path, index=False)

print("\n" + "=" * 60)
print("COMPLETE!")
print(f"Individual trajectories saved in: {OUTPUT_DIR}")
print(f"Combined file: {combined_path}")
print("=" * 60)
print("\nTo load in QGIS:")
print("  1. Layer > Add Layer > Add Delimited Text Layer...")
print(f"  2. Select: {combined_path}")
print("  3. X field = longitude, Y field = latitude")
print("  4. CRS = EPSG:4326")