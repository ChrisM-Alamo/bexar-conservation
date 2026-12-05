import argparse
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple, Union
from zoneinfo import ZoneInfo

import folium
import h3
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from astral import Observer
from astral.sun import elevation as solar_elevation
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from shapely.geometry import Polygon

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

LOCAL_TZ = ZoneInfo("America/Chicago")
API_TOKEN = os.getenv("BIRDWEATHER_TOKEN", "").strip()
STATION_URL = f"https://app.birdweather.com/api/v1/stations/{API_TOKEN}"
BASE_URL = f"{STATION_URL}/detections"
GRAPHQL_URL = "https://app.birdweather.com/graphql"
WATCHLIST_CSV = BASE_DIR / "bexar_priority_watchlist.csv"
OUTPUT_DIR = BASE_DIR / "output"

# San Antonio Home Coordinates (used as fallback if a detection omits GPS)
HOME_LAT = 29.4241   # Replace with your exact backyard lat
HOME_LON = -98.4936  # Replace with your exact backyard lon

# Exact case-sensitive USGS National Map Topographic REST Endpoint
USGS_TOPO_URL = "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}"
USGS_ATTR = 'Tiles courtesy of the <a href="https://usgs.gov/">U.S. Geological Survey</a>'
PROJECT_BRAND = "Project ALAMO — Alamo Landscape & Acoustic Monitoring Observatory"


def load_watchlist(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Loads external species watchlist CSV for dynamic tagging."""
    path = Path(csv_path)
    if not path.exists():
        print(f"Warning: {path} not found. Running without priority species flags.")
        return pd.DataFrame(columns=["scientific_name", "priority_tier", "taxonomic_group", "notes"])

    wl = pd.read_csv(path)
    wl["scientific_name"] = wl["scientific_name"].astype(str).str.strip()
    return wl.drop_duplicates(subset=["scientific_name"])


def verify_api_token() -> None:
    """Ensures BIRDWEATHER_TOKEN is loaded from .env or environment."""
    if not API_TOKEN or API_TOKEN == "YOUR_STATION_API_TOKEN":
        raise ValueError(
            "BIRDWEATHER_TOKEN is missing or unset. Add BIRDWEATHER_TOKEN=<token> to your local .env file."
        )


def _redact_token(message: str) -> str:
    """Scrubs API_TOKEN from error messages so credentials never leak to logs."""
    return message.replace(API_TOKEN, "<REDACTED>") if API_TOKEN else message


def dry_run_auth_check() -> bool:
    """Performs a lightweight API request (limit=1) to confirm BirdWeather authentication."""
    verify_api_token()
    try:
        resp = requests.get(BASE_URL, params={"limit": 1}, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"BirdWeather API request failed: {_redact_token(str(exc))}") from None
    payload = resp.json()
    detections = payload.get("detections", [])
    print(f"Auth OK (HTTP {resp.status_code}). BIRDWEATHER_TOKEN loaded via .env.")
    print(f"Dry-run probe returned {len(detections)} sample detection(s) (limit=1).")
    return True


def get_rolling_window(days: int = 7) -> Tuple[str, str]:
    """Returns ISO-8601 (from, to) timestamps in America/Chicago covering the past `days` from now."""
    now_local = datetime.now(LOCAL_TZ)
    start_local = now_local - timedelta(days=days)
    return start_local.isoformat(timespec="seconds"), now_local.isoformat(timespec="seconds")


def fetch_station_info() -> dict:
    """Fetches station metadata (including station ID and fallback coords) via BirdWeather REST API."""
    verify_api_token()
    try:
        resp = requests.get(STATION_URL, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"BirdWeather station info request failed: {_redact_token(str(exc))}") from None
    return resp.json()


def _build_graphql_period(
    days: int = 7,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> dict:
    """Builds BirdWeather GraphQL InputDuration period object in America/Chicago."""
    if from_date and to_date:
        return {"from": from_date[:10], "to": to_date[:10], "timezone": "America/Chicago"}
    return {"count": days, "unit": "day"}


def _paginate_sensor_history(
    station_id: Union[int, str],
    field_name: str,
    node_fields: str,
    days: int = 7,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> List[dict]:
    """Paginates a BirdWeather GraphQL Sensors history connection (environmentHistory / lightHistory)."""
    query = f"""
    query StationSensorHistory($id: ID!, $after: String, $period: InputDuration) {{
      station(id: $id) {{
        sensors {{
          {field_name}(first: 500, after: $after, period: $period) {{
            pageInfo {{
              hasNextPage
              endCursor
            }}
            nodes {{
              {node_fields}
            }}
          }}
        }}
      }}
    }}
    """
    period = _build_graphql_period(days=days, from_date=from_date, to_date=to_date)
    nodes: List[dict] = []
    after_cursor = None

    while True:
        variables = {"id": str(station_id), "after": after_cursor, "period": period}
        try:
            resp = requests.post(GRAPHQL_URL, json={"query": query, "variables": variables}, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            print(f"Warning: Could not fetch PUC {field_name} ({_redact_token(str(exc))}).")
            break

        if payload.get("errors"):
            print(f"Warning: GraphQL {field_name} returned errors: {payload['errors']}")
            break

        history = (
            (payload.get("data") or {})
            .get("station", {})
            .get("sensors", {})
            .get(field_name)
        )
        if not history:
            break

        batch = history.get("nodes") or []
        nodes.extend(batch)

        page_info = history.get("pageInfo") or {}
        if not page_info.get("hasNextPage") or not page_info.get("endCursor"):
            break

        after_cursor = page_info["endCursor"]
        time.sleep(0.1)

    return nodes


def fetch_environment_history(
    station_id: Union[int, str],
    days: int = 7,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> pd.DataFrame:
    """Fetches historical PUC environmental sensor readings via BirdWeather GraphQL API."""
    nodes = _paginate_sensor_history(
        station_id=station_id,
        field_name="environmentHistory",
        node_fields="timestamp temperature humidity barometricPressure soundPressureLevel aqi voc",
        days=days,
        from_date=from_date,
        to_date=to_date,
    )
    if not nodes:
        return pd.DataFrame()

    env_df = pd.DataFrame(nodes).rename(
        columns={
            "temperature": "environment.temperature",
            "humidity": "environment.humidity",
            "barometricPressure": "environment.pressure",
            "soundPressureLevel": "environment.spl",
            "aqi": "environment.iaq",
            "voc": "environment.voc",
        }
    )
    env_df["timestamp"] = pd.to_datetime(env_df["timestamp"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
    env_df = env_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for col in [
        "environment.temperature",
        "environment.humidity",
        "environment.pressure",
        "environment.spl",
        "environment.iaq",
        "environment.voc",
    ]:
        if col in env_df.columns:
            env_df[col] = pd.to_numeric(env_df[col], errors="coerce")
    if "environment.temperature" in env_df.columns:
        env_df["temp_f"] = (env_df["environment.temperature"] * 9 / 5) + 32
    return env_df


def fetch_light_history(
    station_id: Union[int, str],
    days: int = 7,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> pd.DataFrame:
    """Fetches historical PUC AS7341 spectral light readings via BirdWeather GraphQL API."""
    nodes = _paginate_sensor_history(
        station_id=station_id,
        field_name="lightHistory",
        node_fields="timestamp f1 f2 f3 f4 f5 f6 f7 f8 clear nir",
        days=days,
        from_date=from_date,
        to_date=to_date,
    )
    if not nodes:
        return pd.DataFrame()

    channel_cols = ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "clear", "nir"]
    light_df = pd.DataFrame(nodes).rename(columns={c: f"light.{c}" for c in channel_cols})
    light_df["timestamp"] = pd.to_datetime(light_df["timestamp"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
    light_df = light_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    for c in channel_cols:
        col = f"light.{c}"
        if col in light_df.columns:
            light_df[col] = pd.to_numeric(light_df[col], errors="coerce")

    light_df["blue_alan_ratio"] = compute_blue_alan_ratio(light_df)
    return light_df


def compute_blue_alan_ratio(df: pd.DataFrame) -> pd.Series:
    """Computes Blue ALAN ratio: (f1 + f2 + f3) / clear, guarding against zero/missing clear."""
    required = ["light.f1", "light.f2", "light.f3", "light.clear"]
    if not all(c in df.columns for c in required):
        return pd.Series(np.nan, index=df.index, dtype="float64")

    f1 = pd.to_numeric(df["light.f1"], errors="coerce")
    f2 = pd.to_numeric(df["light.f2"], errors="coerce")
    f3 = pd.to_numeric(df["light.f3"], errors="coerce")
    clear = pd.to_numeric(df["light.clear"], errors="coerce")
    return np.where(clear > 0, (f1 + f2 + f3) / clear, np.nan)


def attach_nearest_stream(
    detections_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    value_cols: List[str],
    tolerance: str = "5min",
) -> pd.DataFrame:
    """Joins a continuous sensor stream onto detections by nearest UTC timestamp."""
    if detections_df.empty or stream_df.empty:
        return detections_df

    available_cols = [c for c in value_cols if c in stream_df.columns]
    if not available_cols:
        return detections_df

    det = detections_df.copy()
    stream = stream_df.copy()

    det["_ts_utc"] = pd.to_datetime(det["timestamp"], utc=True, errors="coerce")
    stream["_ts_utc"] = pd.to_datetime(stream["timestamp"], utc=True, errors="coerce")

    stream_clean = stream[["_ts_utc"] + available_cols].dropna(subset=["_ts_utc"]).sort_values("_ts_utc")
    det_valid = det.dropna(subset=["_ts_utc"]).sort_values("_ts_utc")
    det_invalid = det[det["_ts_utc"].isna()]

    if det_valid.empty or stream_clean.empty:
        return detections_df

    drop_existing = [c for c in available_cols if c in det_valid.columns]
    if drop_existing:
        det_valid = det_valid.drop(columns=drop_existing)

    merged = pd.merge_asof(
        det_valid,
        stream_clean,
        on="_ts_utc",
        direction="nearest",
        tolerance=pd.Timedelta(tolerance),
    )

    if not det_invalid.empty:
        merged = pd.concat([merged, det_invalid], ignore_index=True)

    return merged.drop(columns=["_ts_utc"])


def classify_solar_phase(ts_local: pd.Timestamp, lat: float, lon: float) -> Tuple[float, str]:
    """Classifies a timestamp/location into Day, Twilight, or Astronomical Night using astral."""
    obs = Observer(latitude=float(lat), longitude=float(lon))
    elev = float(solar_elevation(obs, ts_local.to_pydatetime()))
    if elev > 0.0:
        return elev, "Day"
    if elev >= -18.0:
        return elev, "Twilight"
    return elev, "Astronomical Night"


def fetch_api_detections(from_date: str, to_date: str) -> pd.DataFrame:
    """Paginates through BirdWeather V1 REST API for an ISO-8601 or YYYY-MM-DD window."""
    verify_api_token()
    records = []
    cursor = None

    while True:
        params = {"from": from_date, "to": to_date, "limit": 100}
        if cursor:
            params["cursor"] = cursor

        try:
            resp = requests.get(BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"BirdWeather API request failed: {_redact_token(str(exc))}") from None
        batch = resp.json().get("detections", [])
        if not batch:
            break

        records.extend(batch)
        cursor = batch[-1]["id"]
        if len(batch) < 100:
            break
        time.sleep(0.2)

    if not records:
        return pd.DataFrame()

    df = pd.json_normalize(records)
    df["source"] = "Live_API"
    return df


def load_offline_sd_csv(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Normalizes offline PUC_Data.csv from microSD card deployments to match API schema."""
    path = Path(csv_path)
    if not path.exists():
        return pd.DataFrame()

    sd = pd.read_csv(path)
    col_map = {
        "Timestamp": "timestamp",
        "Latitude": "coords.lat",
        "Longitude": "coords.lon",
        "Common Name": "species.commonName",
        "Scientific Name": "species.scientificName",
        "Confidence": "confidence",
        "Temperature": "environment.temperature",
        "Humidity": "environment.humidity",
        "Pressure": "environment.pressure",
        "IAQ": "environment.iaq",
        "VOC": "environment.voc",
        "SPL": "environment.spl",
    }
    sd = sd.rename(columns={k: v for k, v in col_map.items() if k in sd.columns})
    sd["id"] = "sd_" + sd.index.astype(str)
    sd["source"] = "Offline_SD"
    return sd


def process_telemetry_and_watchlist(df: pd.DataFrame, watchlist_df: pd.DataFrame):
    """Cleans coordinates, tags H3 Res 8, joins external watchlist CSV, and builds daily tables."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.tz_convert("America/Chicago")
    df = df.dropna(subset=["timestamp"])
    df["date"] = df["timestamp"].dt.date

    # Defensive coordinate handling (supports coords.lat/lon, lat/lon, or fallback)
    for target_col, fallback_val, candidates in [
        ("coords.lat", HOME_LAT, ("coords.lat", "lat", "latitude")),
        ("coords.lon", HOME_LON, ("coords.lon", "lon", "longitude")),
    ]:
        src_col = next((c for c in candidates if c in df.columns), None)
        series = df[src_col] if src_col is not None else pd.Series(float("nan"), index=df.index)
        df[target_col] = pd.to_numeric(series, errors="coerce").fillna(fallback_val)

    # Normalize species columns if flat names are returned
    for target_col, alt_col in [
        ("species.commonName", "commonName"),
        ("species.scientificName", "scientificName"),
    ]:
        if target_col not in df.columns:
            df[target_col] = df[alt_col] if alt_col in df.columns else ""

    # Uber H3 Resolution 8 spatial index
    df["h3_res8"] = df.apply(
        lambda r: h3.latlng_to_cell(r["coords.lat"], r["coords.lon"], 8), axis=1
    )

    # Merge external CSV watchlist by scientific name
    df["sci_clean"] = df["species.scientificName"].fillna("").astype(str).str.strip()
    if not watchlist_df.empty:
        df = df.merge(
            watchlist_df[["scientific_name", "priority_tier", "taxonomic_group", "notes"]],
            left_on="sci_clean",
            right_on="scientific_name",
            how="left",
        )
    else:
        df["priority_tier"] = ""
        df["taxonomic_group"] = ""
        df["notes"] = ""

    df["priority_tier"] = df["priority_tier"].fillna("")
    df["priority_label"] = df.apply(
        lambda r: f"[{r['priority_tier']}] {r.get('species.commonName', r['sci_clean'])}"
        if r["priority_tier"] != "" else "",
        axis=1,
    )

    # Convert Celsius to Fahrenheit and coerce numeric environment + light fields
    if "environment.temperature" in df.columns:
        df["temp_f"] = (pd.to_numeric(df["environment.temperature"], errors="coerce") * 9 / 5) + 32
    for num_col in [
        "confidence",
        "environment.humidity",
        "environment.pressure",
        "environment.iaq",
        "environment.voc",
        "environment.spl",
        "light.f1",
        "light.f2",
        "light.f3",
        "light.f4",
        "light.f5",
        "light.f6",
        "light.f7",
        "light.f8",
        "light.clear",
        "light.nir",
    ]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # Solar & nocturnal context (San Antonio / detection coordinates in America/Chicago)
    solar_info = df.apply(
        lambda r: classify_solar_phase(r["timestamp"], r["coords.lat"], r["coords.lon"]),
        axis=1,
    )
    df["solar_elevation_deg"] = [s[0] for s in solar_info]
    df["solar_phase"] = [s[1] for s in solar_info]

    # Blue ALAN ratio: (f1 + f2 + f3) / clear
    df["blue_alan_ratio"] = compute_blue_alan_ratio(df)

    # --- 1. PRIORITY DETECTIONS LOG ---
    priority_hits = df[df["priority_tier"] != ""].copy()
    priority_cols = [
        c for c in [
            "timestamp", "solar_phase", "priority_tier", "taxonomic_group", "species.commonName",
            "sci_clean", "confidence", "h3_res8", "temp_f", "environment.pressure",
            "environment.spl", "light.clear", "blue_alan_ratio", "notes", "source"
        ] if c in priority_hits.columns
    ]
    priority_hits = priority_hits[priority_cols].sort_values("timestamp", ascending=False)

    # --- 2. DAILY SUMMARY BY H3 HEX ---
    def summarize_priority(s):
        hits = s[s != ""].value_counts()
        return ", ".join([f"{k} ({v})" for k, v in hits.items()]) if not hits.empty else "None"

    agg_dict = {
        "total_detections": ("id", "count"),
        "unique_species": ("species.commonName", "nunique"),
        "day_det": ("solar_phase", lambda s: int((s == "Day").sum())),
        "twilight_det": ("solar_phase", lambda s: int((s == "Twilight").sum())),
        "nocmig_det": ("solar_phase", lambda s: int((s == "Astronomical Night").sum())),
        "priority_alerts": ("priority_label", summarize_priority),
    }

    optional_env = {
        "temp_f": [("temp_min_f", "min"), ("temp_max_f", "max"), ("temp_avg_f", "mean")],
        "environment.humidity": [("humidity_avg_pct", "mean")],
        "environment.pressure": [("pressure_avg_mb", "mean")],
        "environment.iaq": [("eaqi_avg", "mean")],
        "environment.voc": [("tvoc_max", "max")],
        "environment.spl": [("noise_avg_db", "mean")],
        "light.clear": [("clear_light_avg", "mean")],
        "blue_alan_ratio": [("blue_alan_avg", "mean")],
    }
    for col, specs in optional_env.items():
        if col in df.columns and df[col].notna().any():
            for out_col, fn in specs:
                agg_dict[out_col] = (col, fn)

    daily_summary = (
        df.groupby(["date", "h3_res8"])
        .agg(**agg_dict)
        .reset_index()
        .sort_values(["date", "h3_res8"], ascending=[False, True])
    )
    for col in daily_summary.columns:
        if col == "blue_alan_avg":
            daily_summary[col] = daily_summary[col].round(3)
        elif pd.api.types.is_float_dtype(daily_summary[col]):
            daily_summary[col] = daily_summary[col].round(1)

    return df, daily_summary, priority_hits


def export_h3_folium_map(df: pd.DataFrame, output_html: Union[str, Path] = OUTPUT_DIR / "puc_h3_telemetry_map.html"):
    """Generates a USGS Topo Folium map aggregating detections and sensor telemetry by H3 Res 8."""
    if df.empty:
        print("No data to map.")
        return

    output_path = Path(output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    m = folium.Map(
        location=[df["coords.lat"].mean(), df["coords.lon"].mean()],
        zoom_start=12,
        tiles=USGS_TOPO_URL,
        attr=USGS_ATTR,
        control_scale=True,
    )
    m.get_root().header.add_child(
        folium.Element(
            f"""
            <title>{PROJECT_BRAND}</title>
            <style>
              @media (hover: none), (max-width: 768px) {{
                .leaflet-tooltip {{ display: none !important; }}
              }}
            </style>
            """
        )
    )
    m.get_root().html.add_child(
        folium.Element(
            f"""
            <div style="
                position: fixed;
                top: 12px;
                left: 50%;
                transform: translateX(-50%);
                z-index: 9999;
                background: rgba(15, 23, 42, 0.9);
                color: #f8fafc;
                padding: 6px 12px;
                border-radius: 6px;
                border: 1px solid #334155;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                font-size: clamp(11px, 2.8vw, 13px);
                font-weight: 600;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
                max-width: calc(100vw - 96px);
                text-align: center;
                white-space: normal;
            ">{PROJECT_BRAND}</div>
            """
        )
    )

    for h3_idx, group in df.groupby("h3_res8"):
        boundary = h3.cell_to_boundary(h3_idx)
        poly_coords = [(lon, lat) for lat, lon in boundary]
        geojson_geom = Polygon(poly_coords).__geo_interface__

        total_det = len(group)
        richness = group["species.commonName"].nunique()
        priority_df = group[group["priority_tier"] != ""]
        has_priority = not priority_df.empty

        avg_temp = f"{group['temp_f'].mean():.1f} °F" if "temp_f" in group and group["temp_f"].notna().any() else "N/A"
        avg_press = f"{group['environment.pressure'].mean():.1f} mb" if "environment.pressure" in group and group["environment.pressure"].notna().any() else "N/A"
        avg_db = f"{group['environment.spl'].mean():.1f} dB" if "environment.spl" in group and group["environment.spl"].notna().any() else "N/A"
        avg_alan = (
            f"{group['blue_alan_ratio'].mean():.3f}"
            if "blue_alan_ratio" in group and group["blue_alan_ratio"].notna().any()
            else "N/A"
        )
        phase_counts = group["solar_phase"].value_counts() if "solar_phase" in group else pd.Series(dtype=int)
        solar_split = (
            f"Day {int(phase_counts.get('Day', 0))} | "
            f"Twilight {int(phase_counts.get('Twilight', 0))} | "
            f"Night {int(phase_counts.get('Astronomical Night', 0))}"
        )

        top_species = "<br>".join(
            [f"• {sp} ({cnt})" for sp, cnt in group["species.commonName"].value_counts().head(8).items()]
        )
        priority_html = (
            "<br>".join([f"<b>★ {lbl}</b> ({cnt})" for lbl, cnt in priority_df["priority_label"].value_counts().items()])
            if has_priority else "None recorded"
        )

        # Highlight hexes with SGCN / Range-Expansion alerts in magenta (#ff00ff), standard cells in teal (#008080)
        fill_color = "#ff00ff" if has_priority else "#008080"

        tooltip_html = f"""
        <div style="font-family: sans-serif; font-size: 12px; min-width: 245px;">
            <b>H3 Res 8:</b> {h3_idx}<br>
            <b>Detections:</b> {total_det} | <b>Species:</b> {richness}<br>
            <b>Solar Split:</b> {solar_split}<br>
            <b>Avg Temp:</b> {avg_temp} | <b>Pressure:</b> {avg_press}<br>
            <b>Ambient Noise:</b> {avg_db} | <b>Blue ALAN:</b> {avg_alan}<br>
            <hr style="margin: 4px 0;">
            <b>Watchlist / SGCN Alerts:</b><br>{priority_html}<br>
            <hr style="margin: 4px 0;">
            <b>Top Species:</b><br>{top_species}
        </div>
        """

        folium.GeoJson(
            geojson_geom,
            style_function=lambda _, fc=fill_color: {
                "fillColor": fc,
                "color": fc,
                "weight": 2,
                "fillOpacity": 0.35,
            },
            tooltip=folium.Tooltip(tooltip_html, sticky=True),
            popup=folium.Popup(tooltip_html, max_width=280),
        ).add_to(m)

    m.save(str(output_path))
    print(f"Saved interactive H3 map to {output_path}")


def export_plotly_dashboard(
    df: pd.DataFrame,
    env_df: pd.DataFrame,
    light_df: pd.DataFrame,
    station_name: str = "BirdWeather PUC",
    output_html: Union[str, Path] = OUTPUT_DIR / "puc_backyard_dashboard.html",
) -> None:
    """Generates an interactive 3-panel Plotly HTML dashboard with solar, light, weather, and species analytics."""
    if df.empty:
        print("No detections available for Plotly dashboard.")
        return

    output_path = Path(output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    work = df.copy()
    work["hour"] = work["timestamp"].dt.floor("h")

    # Resample continuous sensor streams to 15-min intervals for responsive interactive plots
    env_plot = pd.DataFrame()
    if not env_df.empty:
        env_idx = env_df.set_index("timestamp")
        env_cols = [c for c in ["temp_f", "environment.pressure", "environment.humidity", "environment.spl"] if c in env_idx.columns]
        if env_cols:
            env_plot = env_idx[env_cols].resample("15min").mean().dropna(how="all").reset_index()

    light_plot = pd.DataFrame()
    if not light_df.empty:
        light_idx = light_df.set_index("timestamp")
        light_cols = [c for c in ["light.clear", "light.nir", "blue_alan_ratio"] if c in light_idx.columns]
        if light_cols:
            light_plot = light_idx[light_cols].resample("15min").mean().dropna(how="all").reset_index()

    day_df = work[work["solar_phase"] == "Day"]
    night_df = work[work["solar_phase"].isin(["Astronomical Night", "Twilight"])]

    fig = make_subplots(
        rows=4,
        cols=1,
        vertical_spacing=0.09,
        row_heights=[0.27, 0.27, 0.23, 0.23],
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
        ],
        subplot_titles=(
            "Hourly Detections by Solar Phase (America/Chicago) & AS7341 Clear Light",
            "Barometric Pressure (mb) & Temperature (°F) vs. Hourly Detection Rate",
            f"Daytime Species ({len(day_df)} detections)",
            f"Night & Twilight Species ({len(night_df)} detections)",
        ),
    )

    # --- PANEL (a): Hourly detections colored by Day / Twilight / Astronomical Night + AS7341 Clear Light ---
    phase_colors = {
        "Day": "#f59e0b",
        "Twilight": "#8b5cf6",
        "Astronomical Night": "#1e3a8a",
    }
    hourly_phase = (
        work.groupby(["hour", "solar_phase"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    for phase, color in phase_colors.items():
        counts = hourly_phase[phase] if phase in hourly_phase.columns else pd.Series(0, index=hourly_phase.index)
        fig.add_trace(
            go.Bar(
                x=hourly_phase.index,
                y=counts,
                name=phase,
                marker_color=color,
                opacity=0.88,
                hovertemplate=f"<b>{phase}</b><br>%{{x|%b %d, %I:%M %p}}<br>Detections: %{{y}}<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

    if not light_plot.empty and "light.clear" in light_plot.columns:
        alan_vals = light_plot["blue_alan_ratio"] if "blue_alan_ratio" in light_plot.columns else pd.Series(np.nan, index=light_plot.index)
        alan_labels = ["N/A" if pd.isna(v) else f"{v:.3f}" for v in alan_vals]
        fig.add_trace(
            go.Scatter(
                x=light_plot["timestamp"],
                y=light_plot["light.clear"],
                name="AS7341 Clear Light",
                mode="lines",
                line={"color": "#06b6d4", "width": 2},
                customdata=alan_labels,
                hovertemplate=(
                    "<b>AS7341 Light</b><br>%{x|%b %d, %I:%M %p}<br>"
                    "Clear: %{y:.0f}<br>Blue ALAN Ratio: %{customdata}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    # --- PANEL (b): Barometric Pressure & Temperature vs. Detection Rate ---
    if not env_plot.empty and "environment.pressure" in env_plot.columns:
        fig.add_trace(
            go.Scatter(
                x=env_plot["timestamp"],
                y=env_plot["environment.pressure"],
                name="Barometric Pressure (mb)",
                mode="lines",
                line={"color": "#2563eb", "width": 2},
                hovertemplate="<b>Pressure</b><br>%{x|%b %d, %I:%M %p}<br>%{y:.1f} mb<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )

    if not env_plot.empty and "temp_f" in env_plot.columns:
        fig.add_trace(
            go.Scatter(
                x=env_plot["timestamp"],
                y=env_plot["temp_f"],
                name="Temperature (°F)",
                mode="lines",
                line={"color": "#ef4444", "width": 2},
                hovertemplate="<b>Temperature</b><br>%{x|%b %d, %I:%M %p}<br>%{y:.1f} °F<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    # Overlay hourly detection-rate bubbles on Panel (b)
    hourly_rate = (
        work.groupby("hour")
        .agg(
            detections=("id", "count"),
            avg_temp_f=("temp_f", "mean") if "temp_f" in work.columns else ("id", lambda s: np.nan),
            avg_press=("environment.pressure", "mean") if "environment.pressure" in work.columns else ("id", lambda s: np.nan),
            avg_spl=("environment.spl", "mean") if "environment.spl" in work.columns else ("id", lambda s: np.nan),
        )
        .reset_index()
    )
    if not hourly_rate.empty:
        y_anchor = hourly_rate["avg_temp_f"]
        use_secondary = True
        if y_anchor.isna().all():
            y_anchor = hourly_rate["detections"]
            use_secondary = False
        max_det = max(int(hourly_rate["detections"].max()), 1)
        marker_sizes = 10 + (hourly_rate["detections"] / max_det) * 20
        fig.add_trace(
            go.Scatter(
                x=hourly_rate["hour"],
                y=y_anchor,
                name="Hourly Detection Rate",
                mode="markers+text",
                text=hourly_rate["detections"].astype(str),
                textposition="top center",
                marker={
                    "size": marker_sizes,
                    "color": "#0d9488",
                    "opacity": 0.85,
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                customdata=[
                    [
                        int(row["detections"]),
                        "N/A" if pd.isna(row["avg_temp_f"]) else f"{row['avg_temp_f']:.1f} °F",
                        "N/A" if pd.isna(row["avg_press"]) else f"{row['avg_press']:.1f} mb",
                        "N/A" if pd.isna(row["avg_spl"]) else f"{row['avg_spl']:.1f} dB",
                    ]
                    for _, row in hourly_rate.iterrows()
                ],
                hovertemplate=(
                    "<b>Hourly Activity</b><br>%{x|%b %d, %I:%M %p}<br>"
                    "Detections/hr: %{customdata[0]}<br>"
                    "Temp: %{customdata[1]} | Pressure: %{customdata[2]}<br>"
                    "Noise: %{customdata[3]}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
            secondary_y=use_secondary,
        )

    # --- PANELS (c) & (d): Full-width Day vs. Night & Twilight Species Breakdown ---
    def _build_species_panel(subset: pd.DataFrame, row_idx: int, is_night_panel: bool, show_colorbar: bool) -> int:
        if subset.empty:
            empty_msg = (
                "No nocturnal / twilight detections in this window"
                if is_night_panel
                else "No daytime detections in this window"
            )
            fig.add_trace(
                go.Scatter(
                    x=[0.5],
                    y=[0.5],
                    mode="text",
                    text=[empty_msg],
                    textfont={"size": 13, "color": "#64748b"},
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=row_idx,
                col=1,
            )
            fig.update_xaxes(visible=False, range=[0, 1], row=row_idx, col=1)
            fig.update_yaxes(visible=False, range=[0, 1], row=row_idx, col=1)
            return 1

        summary = (
            subset.groupby("species.commonName", dropna=False)
            .agg(
                detections=("id", "count"),
                sci_name=("sci_clean", "first"),
                priority_tier=("priority_tier", "first"),
                mean_conf=("confidence", "mean"),
                min_conf=("confidence", "min"),
                max_conf=("confidence", "max"),
                nocmig=("solar_phase", lambda s: int((s == "Astronomical Night").sum())),
                twilight=("solar_phase", lambda s: int((s == "Twilight").sum())),
            )
            .reset_index()
            .sort_values(["detections", "mean_conf"], ascending=[True, True])
        )
        summary["label"] = summary.apply(
            lambda r: f"★ [{r['priority_tier']}] {r['species.commonName']}"
            if r["priority_tier"] != ""
            else str(r["species.commonName"]),
            axis=1,
        )

        def _format_bar_text(r) -> str:
            base = (
                f"{int(r['detections'])} (conf: {r['mean_conf']:.2f})"
                if pd.notna(r["mean_conf"])
                else f"{int(r['detections'])}"
            )
            if not is_night_panel:
                return base
            parts = []
            if r["nocmig"] > 0:
                parts.append(f"{int(r['nocmig'])} Night" if r["twilight"] > 0 else "Night")
            if r["twilight"] > 0:
                parts.append(f"{int(r['twilight'])} Twi" if r["nocmig"] > 0 else "Twilight")
            return f"{base} · {', '.join(parts)}" if parts else base

        summary["bar_text"] = summary.apply(_format_bar_text, axis=1)

        marker_cfg = {
            "color": summary["mean_conf"].fillna(0.0),
            "colorscale": "Viridis",
            "cmin": 0.5,
            "cmax": 1.0,
            "showscale": show_colorbar,
        }
        if show_colorbar:
            marker_cfg["colorbar"] = {
                "title": "Conf",
                "len": 0.20,
                "y": 0.11 if row_idx == 4 else 0.36,
                "thickness": 12,
            }

        hover_phase_line = (
            "Astronomical Night: %{customdata[5]} | Twilight: %{customdata[4]}"
            if is_night_panel
            else "Solar Phase: Day"
        )
        fig.add_trace(
            go.Bar(
                x=summary["detections"],
                y=summary["label"],
                orientation="h",
                name="Night/Twilight Species" if is_night_panel else "Daytime Species",
                text=summary["bar_text"],
                textposition="outside",
                cliponaxis=False,
                marker=marker_cfg,
                customdata=np.stack(
                    [
                        summary["sci_name"],
                        summary["mean_conf"].fillna(0.0),
                        summary["min_conf"].fillna(0.0),
                        summary["max_conf"].fillna(0.0),
                        summary["twilight"],
                        summary["nocmig"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{y}</b> (<i>%{customdata[0]}</i>)<br>"
                    "Detections: %{x}<br>"
                    "Confidence: mean %{customdata[1]:.3f} (min %{customdata[2]:.3f} – max %{customdata[3]:.3f})<br>"
                    f"{hover_phase_line}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row_idx,
            col=1,
        )
        max_x = max(int(summary["detections"].max()), 1)
        fig.update_xaxes(
            title_text="Detections",
            range=[0, max_x * 1.42],
            dtick=1 if max_x <= 10 else None,
            row=row_idx,
            col=1,
        )
        fig.update_yaxes(automargin=True, row=row_idx, col=1)
        return len(summary)

    day_species_cnt = _build_species_panel(day_df, row_idx=3, is_night_panel=False, show_colorbar=night_df.empty)
    night_species_cnt = _build_species_panel(night_df, row_idx=4, is_night_panel=True, show_colorbar=not night_df.empty)
    total_species_rows = day_species_cnt + night_species_cnt

    # KPI subtitle across full telemetry window (2 compact lines for mobile readability)
    avg_temp_str = f"{env_df['temp_f'].mean():.1f} °F" if not env_df.empty and "temp_f" in env_df else "N/A"
    avg_press_str = f"{env_df['environment.pressure'].mean():.1f} mb" if not env_df.empty and "environment.pressure" in env_df else "N/A"
    avg_spl_str = f"{env_df['environment.spl'].mean():.1f} dB" if not env_df.empty and "environment.spl" in env_df else "N/A"
    avg_alan_str = (
        f"{light_df['blue_alan_ratio'].mean():.3f}"
        if not light_df.empty and "blue_alan_ratio" in light_df and light_df["blue_alan_ratio"].notna().any()
        else "N/A"
    )
    night_cnt = int((work["solar_phase"] == "Astronomical Night").sum())
    twi_cnt = int((work["solar_phase"] == "Twilight").sum())

    subtitle_line1 = (
        f"{station_name} · Detections: {len(work)} ({work['species.commonName'].nunique()} spp) | "
        f"Day: {len(day_df)} · Twi: {twi_cnt} · Night: {night_cnt}"
    )
    subtitle_line2 = (
        f"Avg Temp: {avg_temp_str} | Pressure: {avg_press_str} | "
        f"Noise: {avg_spl_str} | Blue ALAN: {avg_alan_str}"
    )

    fig.update_layout(
        title={
            "text": f"<b>{PROJECT_BRAND}</b><br><sup>{subtitle_line1}<br>{subtitle_line2}</sup>",
            "x": 0.02,
            "xanchor": "left",
        },
        barmode="stack",
        template="plotly_white",
        autosize=True,
        height=max(1220, 920 + total_species_rows * 34),
        margin={"l": 56, "r": 72, "t": 125, "b": 48},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0.0},
    )

    # Sync time axis between Panel (a) and Panel (b)
    fig.update_xaxes(matches="x", row=2, col=1)
    fig.update_yaxes(title_text="Detections / hr", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="AS7341 Clear", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Pressure (mb)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Temp (°F)", row=2, col=1, secondary_y=True, showgrid=False)

    html_doc = fig.to_html(
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True, "displaylogo": False},
    )
    mobile_head = f"""<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{PROJECT_BRAND}</title>
  <style>
    html, body {{ margin: 0; padding: 0; width: 100%; overflow-x: hidden; background: #ffffff; }}
    .plotly-graph-div {{ width: 100% !important; }}
    @media (max-width: 768px) {{
      .modebar {{ display: none !important; }}
    }}
  </style>"""
    html_doc = html_doc.replace("<head>", mobile_head, 1)
    output_path.write_text(html_doc, encoding="utf-8")
    print(f"Saved interactive Plotly dashboard to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"{PROJECT_BRAND} — BirdWeather PUC GIS Mapper")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify .env loading, watchlist CSV, and BirdWeather API authentication without writing outputs.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of past days from current America/Chicago time to fetch (default: 7).",
    )
    parser.add_argument(
        "--from-date",
        default=None,
        help="Optional start timestamp/date override (ISO-8601 or YYYY-MM-DD).",
    )
    parser.add_argument(
        "--to-date",
        default=None,
        help="Optional end timestamp/date override (ISO-8601 or YYYY-MM-DD).",
    )
    args = parser.parse_args()

    watchlist = load_watchlist(WATCHLIST_CSV)

    if args.dry_run:
        print(f"Watchlist loaded: {len(watchlist)} species from {WATCHLIST_CSV.name}")
        dry_run_auth_check()
        raise SystemExit(0)

    default_from, default_to = get_rolling_window(days=args.days)
    from_ts = args.from_date or default_from
    to_ts = args.to_date or default_to
    print(f"Fetching BirdWeather detections from {from_ts} to {to_ts}...")

    # 1. Fetch live backyard station detections and PUC environmental + light telemetry
    api_df = fetch_api_detections(from_date=from_ts, to_date=to_ts)
    print(f"Fetched {len(api_df)} detection(s) from BirdWeather API.")

    station_name = "BirdWeather PUC"
    env_df = pd.DataFrame()
    light_df = pd.DataFrame()

    station_info = fetch_station_info()
    station_id = station_info.get("id")
    station_name = station_info.get("name", station_name)

    if station_id is not None:
        env_df = fetch_environment_history(
            station_id=station_id,
            days=args.days,
            from_date=args.from_date,
            to_date=args.to_date,
        )
        print(f"Fetched {len(env_df)} PUC environment reading(s) via GraphQL.")

        light_df = fetch_light_history(
            station_id=station_id,
            days=args.days,
            from_date=args.from_date,
            to_date=args.to_date,
        )
        print(f"Fetched {len(light_df)} PUC AS7341 light reading(s) via GraphQL.")

        if not api_df.empty:
            api_df = attach_nearest_stream(
                api_df,
                env_df,
                value_cols=[
                    "environment.temperature",
                    "environment.humidity",
                    "environment.pressure",
                    "environment.spl",
                    "environment.iaq",
                    "environment.voc",
                ],
                tolerance="5min",
            )
            api_df = attach_nearest_stream(
                api_df,
                light_df,
                value_cols=[
                    "light.f1",
                    "light.f2",
                    "light.f3",
                    "light.f4",
                    "light.f5",
                    "light.f6",
                    "light.f7",
                    "light.f8",
                    "light.clear",
                    "light.nir",
                ],
                tolerance="5min",
            )

    # 2. Optionally merge offline microSD card travel logs
    sd_df = load_offline_sd_csv(BASE_DIR / "PUC_Data.csv")
    combined_df = pd.concat([api_df, sd_df], ignore_index=True)

    # 3. Process summaries, watchlist alerts, Plotly dashboard, and H3 USGS Topo map
    clean_df, daily_table, watchlist_hits = process_telemetry_and_watchlist(combined_df, watchlist)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not daily_table.empty:
        print("\n=== DAILY H3 SUMMARY ===")
        print(daily_table.to_string(index=False))
        daily_table.to_csv(OUTPUT_DIR / "puc_daily_h3_summary.csv", index=False)

    if not watchlist_hits.empty:
        print("\n=== PRIORITY SGCN / WATCHLIST HITS ===")
        print(watchlist_hits.to_string(index=False))
        watchlist_hits.to_csv(OUTPUT_DIR / "puc_priority_alerts.csv", index=False)

    export_plotly_dashboard(
        clean_df,
        env_df=env_df,
        light_df=light_df,
        station_name=station_name,
        output_html=OUTPUT_DIR / "puc_backyard_dashboard.html",
    )
    export_h3_folium_map(clean_df, OUTPUT_DIR / "puc_h3_telemetry_map.html")