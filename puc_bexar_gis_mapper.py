import argparse
import html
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

    # Build BirdWeather web spectrogram URL for Live API detections
    if "id" in df.columns and "source" in df.columns:
        df["detection_url"] = df.apply(
            lambda r: f"https://app.birdweather.com/detections/{r['id']}"
            if r.get("source") == "Live_API" and pd.notna(r.get("id"))
            else "",
            axis=1,
        )
    else:
        df["detection_url"] = ""

    # --- 1. PRIORITY DETECTIONS LOG ---
    priority_hits = df[df["priority_tier"] != ""].copy()
    priority_cols = [
        c for c in [
            "timestamp", "solar_phase", "priority_tier", "taxonomic_group", "species.commonName",
            "sci_clean", "confidence", "h3_res8", "temp_f", "environment.pressure",
            "environment.spl", "light.clear", "blue_alan_ratio", "detection_url", "soundscape.url", "notes", "source"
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


def _confidence_color(conf: float) -> str:
    """Maps detection confidence (0.5–1.0) to a readable teal-emerald gradient hex."""
    if pd.isna(conf):
        return "#64748b"
    if conf >= 0.90:
        return "#16a34a"
    if conf >= 0.80:
        return "#0d9488"
    if conf >= 0.70:
        return "#0284c7"
    return "#475569"


def _render_species_card_html(subset: pd.DataFrame, title: str, is_night_panel: bool) -> str:
    """Builds a responsive HTML species breakdown card with confidence bars and phase badges."""
    count_badge = f"{len(subset)} detection{'s' if len(subset) != 1 else ''}"
    if subset.empty:
        empty_msg = (
            "No nocturnal or twilight detections recorded in this window."
            if is_night_panel
            else "No daytime detections recorded in this window."
        )
        return f"""
        <section class="card species-card">
          <div class="card-head">
            <h2>{html.escape(title)}</h2>
            <span class="pill pill-muted">{count_badge}</span>
          </div>
          <p class="empty-note">{empty_msg}</p>
        </section>
        """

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
        .sort_values(["detections", "mean_conf"], ascending=[False, False])
    )
    max_det = max(int(summary["detections"].max()), 1)

    rows_html = []
    for _, r in summary.iterrows():
        common = html.escape(str(r["species.commonName"]))
        sci = html.escape(str(r["sci_name"])) if r["sci_name"] else ""
        tier = str(r["priority_tier"]).strip()
        det = int(r["detections"])
        pct = max(6, int(round((det / max_det) * 100)))
        bar_color = _confidence_color(r["mean_conf"])

        tier_badge = (
            f'<span class="pill pill-priority">★ {html.escape(tier)}</span>'
            if tier
            else ""
        )
        phase_badges = ""
        if is_night_panel:
            if r["nocmig"] > 0:
                phase_badges += f'<span class="pill pill-night">{int(r["nocmig"])} Night</span>'
            if r["twilight"] > 0:
                phase_badges += f'<span class="pill pill-twi">{int(r["twilight"])} Twi</span>'

        conf_str = f"conf {r['mean_conf']:.2f}" if pd.notna(r["mean_conf"]) else "conf N/A"
        conf_range = (
            f" · range {r['min_conf']:.2f}–{r['max_conf']:.2f}"
            if pd.notna(r["min_conf"]) and pd.notna(r["max_conf"]) and det > 1
            else ""
        )

        rows_html.append(
            f"""
            <div class="sp-row">
              <div class="sp-top">
                <div class="sp-name-wrap">
                  <span class="sp-common">{common}</span>
                  {tier_badge}
                </div>
                <div class="sp-metrics">
                  <span class="sp-count">{det}</span>
                  <span class="sp-conf">{conf_str}</span>
                  {phase_badges}
                </div>
              </div>
              <div class="sp-sub"><i>{sci}</i>{conf_range}</div>
              <div class="bar-track">
                <div class="bar-fill" style="width: {pct}%; background-color: {bar_color};"></div>
              </div>
            </div>
            """
        )

    return f"""
    <section class="card species-card">
      <div class="card-head">
        <h2>{html.escape(title)}</h2>
        <span class="pill pill-muted">{count_badge}</span>
      </div>
      <div class="conf-legend">
        <span>Bar color = Mean Confidence:</span>
        <span><i style="background:#475569"></i>&lt;0.70</span>
        <span><i style="background:#0284c7"></i>0.70+</span>
        <span><i style="background:#0d9488"></i>0.80+</span>
        <span><i style="background:#16a34a"></i>0.90+</span>
      </div>
      <div class="sp-list">
        {''.join(rows_html)}
      </div>
    </section>
    """


def _render_priority_alerts_card_html(df: pd.DataFrame, max_rows: int = 10) -> str:
    """Builds a compact Recent Watchlist & SGCN Alerts card with tap-to-listen BirdWeather audio links."""
    hits = df[df["priority_tier"] != ""].copy() if "priority_tier" in df.columns else pd.DataFrame()
    total_hits = len(hits)
    badge = f"{total_hits} alert{'s' if total_hits != 1 else ''}"

    if hits.empty:
        return f"""
        <section class="card">
          <div class="card-head">
            <h2>Recent Watchlist &amp; SGCN Alerts</h2>
            <span class="pill pill-muted">{badge}</span>
          </div>
          <p class="empty-note">No priority watchlist species detected in this window.</p>
        </section>
        """

    hits = hits.sort_values("timestamp", ascending=False).head(max_rows)
    items_html = []
    for _, r in hits.iterrows():
        ts_str = r["timestamp"].strftime("%b %d, %I:%M %p") if pd.notna(r.get("timestamp")) else ""
        common = html.escape(str(r.get("species.commonName") or r.get("sci_clean") or "Unknown"))
        tier = html.escape(str(r.get("priority_tier", "")))
        phase = str(r.get("solar_phase", ""))
        phase_cls = "pill-night" if phase == "Astronomical Night" else ("pill-twi" if phase == "Twilight" else "pill-day")
        phase_lbl = "Night" if phase == "Astronomical Night" else phase

        conf = r.get("confidence")
        conf_txt = f"conf {conf:.2f}" if pd.notna(conf) else ""
        env_bits = []
        if pd.notna(r.get("temp_f")):
            env_bits.append(f"{r['temp_f']:.1f} °F")
        if pd.notna(r.get("environment.pressure")):
            env_bits.append(f"{r['environment.pressure']:.0f} mb")
        if pd.notna(r.get("environment.spl")):
            env_bits.append(f"{r['environment.spl']:.1f} dB")
        meta_parts = [p for p in [ts_str, conf_txt, " · ".join(env_bits)] if p]

        det_url = str(r.get("detection_url", "") or "").strip()
        if not det_url and r.get("source") == "Live_API" and pd.notna(r.get("id")):
            det_url = f"https://app.birdweather.com/detections/{r['id']}"
        clip_url = str(r.get("soundscape.url", "") or "").strip()
        target_url = det_url if det_url.startswith("http") else (clip_url if clip_url.startswith("http") else "")
        listen_btn = (
            f'<a class="listen-btn" href="{html.escape(target_url)}" target="_blank" rel="noopener noreferrer">Spectrogram &#8599;</a>'
            if target_url
            else ""
        )

        items_html.append(
            f"""
            <div class="alert-row">
              <div class="alert-main">
                <div class="sp-name-wrap">
                  <span class="sp-common">{common}</span>
                  <span class="pill pill-priority">★ {tier}</span>
                  <span class="pill {phase_cls}">{html.escape(phase_lbl)}</span>
                </div>
                <div class="sp-sub">{html.escape(" · ".join(meta_parts))}</div>
              </div>
              {listen_btn}
            </div>
            """
        )

    showing_note = f" (latest {max_rows} of {total_hits})" if total_hits > max_rows else ""
    return f"""
    <section class="card">
      <div class="card-head">
        <h2>Recent Watchlist &amp; SGCN Alerts{showing_note}</h2>
        <span class="pill pill-priority">{badge}</span>
      </div>
      <div class="alert-list">
        {''.join(items_html)}
      </div>
    </section>
    """


def export_plotly_dashboard(
    df: pd.DataFrame,
    env_df: pd.DataFrame,
    light_df: pd.DataFrame,
    station_name: str = "BirdWeather PUC",
    station_id: Optional[Union[int, str]] = None,
    output_html: Union[str, Path] = OUTPUT_DIR / "puc_backyard_dashboard.html",
) -> None:
    """Generates a mobile-first responsive HTML dashboard with independent Plotly charts and Day/Night species cards."""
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

    # --- CHART 1: Hourly Detections by Solar Phase + AS7341 Clear Light ---
    fig_activity = make_subplots(specs=[[{"secondary_y": True}]])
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
        fig_activity.add_trace(
            go.Bar(
                x=hourly_phase.index,
                y=counts,
                name=phase,
                marker_color=color,
                opacity=0.9,
                hovertemplate=f"<b>{phase}</b><br>%{{x|%b %d, %I:%M %p}}<br>Detections: %{{y}}<extra></extra>",
            ),
            secondary_y=False,
        )

    if not light_plot.empty and "light.clear" in light_plot.columns:
        alan_vals = light_plot["blue_alan_ratio"] if "blue_alan_ratio" in light_plot.columns else pd.Series(np.nan, index=light_plot.index)
        alan_labels = ["N/A" if pd.isna(v) else f"{v:.3f}" for v in alan_vals]
        fig_activity.add_trace(
            go.Scatter(
                x=light_plot["timestamp"],
                y=light_plot["light.clear"],
                name="AS7341 Clear",
                mode="lines",
                line={"color": "#06b6d4", "width": 2},
                customdata=alan_labels,
                hovertemplate=(
                    "<b>AS7341 Light</b><br>%{x|%b %d, %I:%M %p}<br>"
                    "Clear: %{y:.0f}<br>Blue ALAN Ratio: %{customdata}<extra></extra>"
                ),
            ),
            secondary_y=True,
        )

    fig_activity.update_layout(
        barmode="stack",
        template="plotly_white",
        autosize=True,
        height=310,
        margin={"l": 44, "r": 46, "t": 12, "b": 68},
        font={"size": 11},
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    fig_activity.update_yaxes(title_text="Det / hr", title_standoff=6, secondary_y=False)
    fig_activity.update_yaxes(title_text="Clear Light", title_standoff=6, secondary_y=True, showgrid=False)
    fig_activity.update_xaxes(tickformat="%b %d\n%I %p")

    # --- CHART 2: Barometric Pressure & Temperature vs. Hourly Detection Rate ---
    fig_weather = make_subplots(specs=[[{"secondary_y": True}]])
    if not env_plot.empty and "environment.pressure" in env_plot.columns:
        fig_weather.add_trace(
            go.Scatter(
                x=env_plot["timestamp"],
                y=env_plot["environment.pressure"],
                name="Pressure (mb)",
                mode="lines",
                line={"color": "#2563eb", "width": 2},
                hovertemplate="<b>Pressure</b><br>%{x|%b %d, %I:%M %p}<br>%{y:.1f} mb<extra></extra>",
            ),
            secondary_y=False,
        )

    if not env_plot.empty and "temp_f" in env_plot.columns:
        fig_weather.add_trace(
            go.Scatter(
                x=env_plot["timestamp"],
                y=env_plot["temp_f"],
                name="Temp (°F)",
                mode="lines",
                line={"color": "#ef4444", "width": 2},
                hovertemplate="<b>Temperature</b><br>%{x|%b %d, %I:%M %p}<br>%{y:.1f} °F<extra></extra>",
            ),
            secondary_y=True,
        )

    if not env_plot.empty and "environment.humidity" in env_plot.columns:
        fig_weather.add_trace(
            go.Scatter(
                x=env_plot["timestamp"],
                y=env_plot["environment.humidity"],
                name="Humidity (%)",
                mode="lines",
                line={"color": "#0891b2", "width": 1.8, "dash": "dash"},
                visible="legendonly",
                hovertemplate="<b>Humidity</b><br>%{x|%b %d, %I:%M %p}<br>%{y:.1f}%<extra></extra>",
            ),
            secondary_y=True,
        )

    if not env_plot.empty and "environment.spl" in env_plot.columns:
        fig_weather.add_trace(
            go.Scatter(
                x=env_plot["timestamp"],
                y=env_plot["environment.spl"],
                name="Noise (dB)",
                mode="lines",
                line={"color": "#9333ea", "width": 1.8, "dash": "dot"},
                visible="legendonly",
                hovertemplate="<b>Ambient Noise</b><br>%{x|%b %d, %I:%M %p}<br>%{y:.1f} dB<extra></extra>",
            ),
            secondary_y=True,
        )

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
        marker_sizes = 10 + (hourly_rate["detections"] / max_det) * 16
        fig_weather.add_trace(
            go.Scatter(
                x=hourly_rate["hour"],
                y=y_anchor,
                name="Detections / hr",
                mode="markers+text",
                text=hourly_rate["detections"].astype(str),
                textposition="top center",
                marker={
                    "size": marker_sizes,
                    "color": "#0d9488",
                    "opacity": 0.88,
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
            secondary_y=use_secondary,
        )

    fig_weather.update_layout(
        template="plotly_white",
        autosize=True,
        height=310,
        margin={"l": 50, "r": 46, "t": 12, "b": 68},
        font={"size": 11},
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    fig_weather.update_yaxes(title_text="Pressure (mb)", title_standoff=6, secondary_y=False)
    fig_weather.update_yaxes(title_text="Temp (°F)", title_standoff=6, secondary_y=True, showgrid=False)
    fig_weather.update_xaxes(tickformat="%b %d\n%I %p")

    plotly_cfg = {"responsive": True, "displaylogo": False}
    activity_div = fig_activity.to_html(include_plotlyjs=False, full_html=False, config=plotly_cfg)
    weather_div = fig_weather.to_html(include_plotlyjs=False, full_html=False, config=plotly_cfg)

    day_card_html = _render_species_card_html(day_df, "Daytime Species", is_night_panel=False)
    night_card_html = _render_species_card_html(night_df, "Night & Twilight Species", is_night_panel=True)
    alerts_card_html = _render_priority_alerts_card_html(work, max_rows=10)

    # KPI values across full telemetry window (Blue ALAN restricted to Astronomical Night only)
    avg_temp_str = f"{env_df['temp_f'].mean():.1f} °F" if not env_df.empty and "temp_f" in env_df else "N/A"
    avg_press_str = f"{env_df['environment.pressure'].mean():.1f} mb" if not env_df.empty and "environment.pressure" in env_df else "N/A"
    avg_spl_str = f"{env_df['environment.spl'].mean():.1f} dB" if not env_df.empty and "environment.spl" in env_df else "N/A"

    avg_alan_str = "N/A"
    alan_sub = "Night (f1+f2+f3)/clear"
    if not light_df.empty and "timestamp" in light_df.columns:
        station_lat = float(work["coords.lat"].mean()) if "coords.lat" in work.columns else HOME_LAT
        station_lon = float(work["coords.lon"].mean()) if "coords.lon" in work.columns else HOME_LON
        obs = Observer(latitude=station_lat, longitude=station_lon)
        night_mask = light_df["timestamp"].apply(lambda ts: float(solar_elevation(obs, ts.to_pydatetime())) < -18.0)
        night_light = light_df[night_mask]
        if not night_light.empty:
            valid_night_alan = night_light["blue_alan_ratio"].dropna() if "blue_alan_ratio" in night_light else pd.Series(dtype=float)
            if not valid_night_alan.empty:
                avg_alan_str = f"{valid_night_alan.mean():.3f}"
            else:
                avg_alan_str = "Dark (0)"
                alan_sub = "Night · clear = 0"

    night_cnt = int((work["solar_phase"] == "Astronomical Night").sum())
    twi_cnt = int((work["solar_phase"] == "Twilight").sum())
    updated_str = datetime.now(LOCAL_TZ).strftime("%b %d, %Y %I:%M %p %Z")
    station_label_html = (
        f'<a href="https://app.birdweather.com/stations/{html.escape(str(station_id))}" '
        f'target="_blank" rel="noopener noreferrer" style="color:#0284c7;text-decoration:none;font-weight:700;">'
        f'{html.escape(station_name)} &#8599;</a>'
        if station_id is not None
        else f"<b>{html.escape(station_name)}</b>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(PROJECT_BRAND)}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      overflow-x: hidden;
      background: #f1f5f9;
      color: #0f172a;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    .page {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .dash-header {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 14px 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .dash-title-row {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 6px;
      margin-bottom: 12px;
    }}
    .dash-title-row h1 {{
      margin: 0;
      font-size: clamp(1rem, 2.8vw, 1.3rem);
      color: #0f172a;
    }}
    .dash-meta {{
      font-size: 0.78rem;
      color: #64748b;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(112px, 1fr));
      gap: 8px;
    }}
    .kpi {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 8px 10px;
    }}
    .kpi-label {{
      font-size: 0.68rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #64748b;
      margin-bottom: 2px;
    }}
    .kpi-val {{
      font-size: 0.98rem;
      font-weight: 700;
      color: #0f172a;
    }}
    .kpi-sub {{
      font-size: 0.7rem;
      color: #64748b;
      margin-top: 1px;
    }}
    .card {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 12px 14px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      min-width: 0;
    }}
    .card-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .card h2 {{
      margin: 0;
      font-size: 0.95rem;
      font-weight: 600;
      color: #0f172a;
    }}
    .chart-wrap {{
      width: 100%;
      overflow: hidden;
    }}
    .plotly-graph-div {{
      width: 100% !important;
    }}
    .species-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 14px;
    }}
    .conf-legend {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 0.72rem;
      color: #64748b;
      margin-bottom: 10px;
    }}
    .conf-legend i {{
      display: inline-block;
      width: 9px;
      height: 9px;
      border-radius: 2px;
      margin-right: 3px;
      vertical-align: middle;
    }}
    .sp-list {{
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .sp-row {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .sp-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }}
    .sp-name-wrap {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}
    .sp-common {{
      font-size: 0.88rem;
      font-weight: 600;
      color: #0f172a;
    }}
    .sp-metrics {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
      font-size: 0.76rem;
    }}
    .sp-count {{
      font-weight: 700;
      color: #0f172a;
    }}
    .sp-conf {{
      color: #475569;
    }}
    .sp-sub {{
      font-size: 0.74rem;
      color: #64748b;
    }}
    .bar-track {{
      width: 100%;
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.68rem;
      font-weight: 600;
      line-height: 1.3;
    }}
    .pill-muted {{ background: #e2e8f0; color: #334155; }}
    .pill-priority {{ background: #fae8ff; color: #86198f; }}
    .pill-night {{ background: #dbeafe; color: #1e3a8a; }}
    .pill-twi {{ background: #ede9fe; color: #5b21b6; }}
    .pill-day {{ background: #fef3c7; color: #92400e; }}
    .alert-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .alert-row {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding: 8px 10px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
    }}
    .alert-main {{
      display: flex;
      flex-direction: column;
      gap: 3px;
      min-width: 0;
    }}
    .listen-btn {{
      display: inline-block;
      padding: 5px 10px;
      border-radius: 6px;
      background: #0284c7;
      color: #ffffff;
      text-decoration: none;
      font-size: 0.75rem;
      font-weight: 600;
      white-space: nowrap;
      flex-shrink: 0;
    }}
    .listen-btn:hover {{
      background: #0369a1;
    }}
    .empty-note {{
      font-size: 0.84rem;
      color: #64748b;
      margin: 8px 0 4px;
    }}
    @media (max-width: 768px) {{
      .page {{ padding: 10px; gap: 10px; }}
      .dash-header, .card {{ padding: 10px 12px; }}
      .species-grid {{ grid-template-columns: 1fr; }}
      .modebar {{ display: none !important; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="dash-header">
      <div class="dash-title-row">
        <span class="dash-meta">Station: {station_label_html} · Rolling 7-Day Telemetry · Updated {html.escape(updated_str)}</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Detections</div>
          <div class="kpi-val">{len(work)}</div>
          <div class="kpi-sub">{work['species.commonName'].nunique()} species</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Solar Split</div>
          <div class="kpi-val">{len(day_df)} / {twi_cnt} / {night_cnt}</div>
          <div class="kpi-sub">Day · Twi · Night</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Avg Temp</div>
          <div class="kpi-val">{avg_temp_str}</div>
          <div class="kpi-sub">PUC Sensor</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Pressure</div>
          <div class="kpi-val">{avg_press_str}</div>
          <div class="kpi-sub">Barometric</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Ambient Noise</div>
          <div class="kpi-val">{avg_spl_str}</div>
          <div class="kpi-sub">Average SPL</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Night Blue ALAN</div>
          <div class="kpi-val">{avg_alan_str}</div>
          <div class="kpi-sub">{alan_sub}</div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Hourly Detections by Solar Phase &amp; AS7341 Clear Light</h2>
        <span class="pill pill-muted">America/Chicago</span>
      </div>
      <div class="chart-wrap">{activity_div}</div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Barometric Pressure &amp; Temperature vs. Detection Rate</h2>
        <span class="pill pill-muted">Rolling 7-Day · 15-min Avg · Tap legend for Humidity/Noise</span>
      </div>
      <div class="chart-wrap">{weather_div}</div>
    </section>

    <div class="species-grid">
      {day_card_html}
      {night_card_html}
    </div>

    {alerts_card_html}
  </main>
</body>
</html>
"""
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
        station_id=station_id,
        output_html=OUTPUT_DIR / "puc_backyard_dashboard.html",
    )
    export_h3_folium_map(clean_df, OUTPUT_DIR / "puc_h3_telemetry_map.html")