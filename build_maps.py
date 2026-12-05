import argparse
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional
from zoneinfo import ZoneInfo

import branca.colormap as cm
import folium
from folium.features import GeoJsonPopup, GeoJsonTooltip
import h3
import pandas as pd
from pyinaturalist import get_observations

BASE_DIR = Path(__file__).resolve().parent
LOCAL_TZ = ZoneInfo("America/Chicago")

DATA_FILE = BASE_DIR / "bexar_rolling_12mo.parquet"
PRIORITY_WATCHLIST_CSV = BASE_DIR / "bexar_priority_watchlist.csv"
INVASIVE_WATCHLIST_CSV = BASE_DIR / "bexar_invasive_watchlist.csv"
RICHNESS_MAP_HTML = BASE_DIR / "map_richness_gaps.html"
THREATS_MAP_HTML = BASE_DIR / "map_conservation_threats.html"

USGS_TOPO_URL = "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}"
USGS_ATTR = 'Tiles courtesy of the <a href="https://usgs.gov/">U.S. Geological Survey</a>'

BEXAR_PLACE_ID = 49994
H3_RESOLUTION = 8


def load_watchlist_map(csv_path: Path, tier_filter: Optional[str] = None) -> Dict[str, str]:
    """Loads a {scientific_name: common_name} lookup dict from an external CSV watchlist."""
    if not csv_path.exists():
        print(f"Warning: {csv_path.name} not found. Proceeding with an empty watchlist.")
        return {}

    wl = pd.read_csv(csv_path)
    if "scientific_name" not in wl.columns:
        print(f"Warning: {csv_path.name} missing 'scientific_name' column. Proceeding with an empty watchlist.")
        return {}

    if tier_filter and "priority_tier" in wl.columns:
        wl = wl[wl["priority_tier"].astype(str).str.contains(tier_filter, case=False, na=False)]

    wl = wl.dropna(subset=["scientific_name"]).copy()
    wl["scientific_name"] = wl["scientific_name"].astype(str).str.strip()
    if "common_name" in wl.columns:
        wl["common_name"] = wl["common_name"].fillna("").astype(str).str.strip()
    else:
        wl["common_name"] = ""

    mapping: Dict[str, str] = {}
    for _, row in wl.drop_duplicates(subset=["scientific_name"]).iterrows():
        sci = row["scientific_name"]
        if sci:
            mapping[sci] = row["common_name"] or sci

    print(f"Loaded {len(mapping)} taxa from {csv_path.name}" + (f" (tier filter: {tier_filter})" if tier_filter else "") + ".")
    return mapping


def resolve_watchlist_common_names(scientific_names: pd.Series, watchlist_map: Dict[str, str]) -> pd.Series:
    """Maps observed scientific names to approachable common names (supporting exact species & genus rows)."""
    if not watchlist_map:
        return pd.Series("", index=scientific_names.index, dtype="object")

    # Sort longest scientific name first so exact species entries beat genus-level entries
    compiled = [
        (
            sci,
            common,
            " " not in sci,
            re.compile(rf"^{re.escape(sci)}(?:\s|$)", flags=re.IGNORECASE),
        )
        for sci, common in sorted(watchlist_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    ]

    cleaned = scientific_names.fillna("").astype(str).str.strip()
    unique_lookup: Dict[str, str] = {}
    for obs_name in cleaned.unique():
        if not obs_name:
            unique_lookup[obs_name] = ""
            continue
        matched_label = ""
        for sci, common, is_genus, regex in compiled:
            if regex.match(obs_name):
                if is_genus:
                    base_common = re.sub(r"\s*\(Genus\)\s*$", "", common, flags=re.IGNORECASE).strip() or sci
                    matched_label = (
                        f"{base_common} ({obs_name})"
                        if obs_name.lower() != sci.lower()
                        else base_common
                    )
                else:
                    matched_label = common
                break
        unique_lookup[obs_name] = matched_label

    return cleaned.map(unique_lookup).fillna("")


def build_maps(skip_fetch: bool = False) -> None:
    texas_invasives = load_watchlist_map(INVASIVE_WATCHLIST_CSV)
    texas_sgcn = load_watchlist_map(PRIORITY_WATCHLIST_CSV, tier_filter="SGCN")

    # 1. Load Existing Buffer or Initialize Empty
    if DATA_FILE.exists():
        df_existing = pd.read_parquet(DATA_FILE)
        print(f"Loaded existing baseline: {len(df_existing):,} observations.")
    else:
        df_existing = pd.DataFrame(columns=["id", "observed_on", "latitude", "longitude", "scientific_name"])
        print("No baseline file found. Starting fresh.")

    # 2. Query Recent Window (10-day lookback to catch late-synced observations)
    today = datetime.now(LOCAL_TZ)
    lookback_date = (today - timedelta(days=10)).strftime("%Y-%m-%d")
    cutoff_date = (today - timedelta(days=365)).strftime("%Y-%m-%d")

    recent_records = []
    if not skip_fetch:
        print(f"Fetching recent observations since {lookback_date}...")
        page = 1
        while True:
            resp = get_observations(
                place_id=BEXAR_PLACE_ID,
                quality_grade="research",
                d1=lookback_date,
                geo=True,
                geoprivacy="open",
                per_page=200,
                page=page,
            )
            results = resp.get("results", [])
            if not results or page > 40:  # 40 pages = 8,000 observations, more than enough for a week
                break

            for obs in results:
                geojson = obs.get("geojson")
                if geojson and "coordinates" in geojson:
                    lon, lat = geojson["coordinates"]
                    taxon = obs.get("taxon") or {}
                    obs_date = obs.get("observed_on_details", {}).get("date") or str(obs.get("observed_on", ""))[:10]
                    recent_records.append({
                        "id": obs["id"],
                        "observed_on": obs_date,
                        "scientific_name": taxon.get("name", "Unknown"),
                        "latitude": lat,
                        "longitude": lon,
                    })
            page += 1
            time.sleep(0.5)

        print(f"Retrieved {len(recent_records):,} new/updated observations from API.")
    else:
        print("Skipping iNaturalist API fetch (--skip-fetch); rebuilding maps from existing parquet.")

    # 3. Concatenate, Deduplicate, and Apply 12-Month Rolling Window
    if recent_records:
        df_new = pd.DataFrame(recent_records)
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = df_existing.copy()

    # Ensure valid coordinates and drop duplicates (keep newest record)
    df = df.dropna(subset=["latitude", "longitude", "observed_on"])
    df = df.drop_duplicates(subset=["id"], keep="last")

    # Rolling 12-Month Filter: Drop observations older than 365 days
    df = df[df["observed_on"] >= cutoff_date]
    print(f"Total rolling active observations (last 365 days): {len(df):,}")

    # Save updated dataset back to Parquet
    if not skip_fetch:
        df.to_parquet(DATA_FILE, compression="snappy", index=False)

    # ---------------------------------------------------------
    # 4. Process H3 Grids & Generate Maps
    # ---------------------------------------------------------
    df["invasive_name"] = resolve_watchlist_common_names(df["scientific_name"], texas_invasives)
    df["sgcn_name"] = resolve_watchlist_common_names(df["scientific_name"], texas_sgcn)
    df["is_invasive"] = df["invasive_name"] != ""
    df["is_sgcn"] = df["sgcn_name"] != ""
    print(f"Matched {int(df['is_invasive'].sum()):,} invasive obs and {int(df['is_sgcn'].sum()):,} SGCN obs.")

    df["h3_cell"] = df.apply(lambda r: h3.latlng_to_cell(r["latitude"], r["longitude"], H3_RESOLUTION), axis=1)

    hex_summary = df.groupby("h3_cell").agg(
        total_obs=("id", "count"),
        species_richness=("scientific_name", "nunique"),
        invasive_obs=("is_invasive", "sum"),
        sgcn_obs=("is_sgcn", "sum"),
    ).reset_index()

    def format_counted_species(names: pd.Series) -> str:
        counts = names.value_counts()
        ordered = sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
        return ", ".join(f"{name} ({int(cnt)})" for name, cnt in ordered)

    inv_richness = df[df["is_invasive"]].groupby("h3_cell")["invasive_name"].agg(
        invasive_richness="nunique",
        invasive_list=format_counted_species,
    ).reset_index()

    sgcn_richness = df[df["is_sgcn"]].groupby("h3_cell")["sgcn_name"].agg(
        sgcn_richness="nunique",
        sgcn_list=format_counted_species,
    ).reset_index()

    hex_summary = hex_summary.merge(inv_richness, on="h3_cell", how="left").merge(sgcn_richness, on="h3_cell", how="left")
    hex_summary["invasive_richness"] = hex_summary["invasive_richness"].fillna(0).astype(int)
    hex_summary["invasive_list"] = hex_summary["invasive_list"].fillna("None")
    hex_summary["sgcn_richness"] = hex_summary["sgcn_richness"].fillna(0).astype(int)
    hex_summary["sgcn_list"] = hex_summary["sgcn_list"].fillna("None")
    hex_summary["is_under_surveyed"] = hex_summary["total_obs"] <= 5

    def make_geojson(df_sub):
        feats = []
        for _, row in df_sub.iterrows():
            b = h3.cell_to_boundary(row["h3_cell"])
            coords = [[lng, lat] for lat, lng in b]
            coords.append(coords[0])
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coords]},
                "properties": {col: row[col] for col in df_sub.columns},
            })
        return {"type": "FeatureCollection", "features": feats}

    def init_base_map():
        m = folium.Map(location=[29.4241, -98.4936], zoom_start=10, tiles=None)
        folium.TileLayer(
            tiles=USGS_TOPO_URL,
            attr=USGS_ATTR,
            name="USGS Topo Base",
            control=True,
        ).add_to(m)
        m.get_root().header.add_child(
            folium.Element(
                """
                <style>
                  .leaflet-tooltip, .leaflet-popup-content {
                    max-width: min(300px, 76vw) !important;
                    white-space: normal !important;
                    overflow-wrap: break-word !important;
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
                    font-size: 12px;
                    line-height: 1.35;
                  }
                  .leaflet-popup-content {
                    margin: 10px 12px !important;
                  }
                  .leaflet-popup-content table {
                    border-collapse: collapse;
                    width: 100%;
                    font-size: 12px;
                    line-height: 1.35;
                  }
                  .leaflet-popup-content th {
                    text-align: left;
                    vertical-align: top;
                    white-space: nowrap;
                    padding: 2px 8px 2px 0;
                    color: #0f172a;
                  }
                  .leaflet-popup-content td {
                    vertical-align: top;
                    padding: 2px 0;
                    color: #334155;
                  }
                  .alamo-legend {
                    position: fixed;
                    bottom: 18px;
                    left: 10px;
                    z-index: 1000;
                    background: rgba(255, 255, 255, 0.94);
                    border: 1px solid #cbd5e1;
                    border-radius: 8px;
                    padding: 8px 10px;
                    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.16);
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
                    font-size: 11px;
                    line-height: 1.35;
                    color: #0f172a;
                    max-width: min(230px, 64vw);
                  }
                  .alamo-legend-title {
                    font-weight: 700;
                    margin-bottom: 4px;
                    font-size: 11px;
                  }
                  .alamo-legend-row {
                    display: flex;
                    align-items: center;
                    gap: 6px;
                    margin-top: 3px;
                  }
                  .alamo-swatch {
                    width: 11px;
                    height: 11px;
                    border-radius: 3px;
                    flex-shrink: 0;
                    border: 1px solid rgba(15, 23, 42, 0.25);
                  }
                  .alamo-grad-bar {
                    height: 9px;
                    border-radius: 4px;
                    background: linear-gradient(to right, #ffffd9, #c7e9b4, #41b6c4, #225ea8, #081d58);
                    border: 1px solid rgba(15, 23, 42, 0.2);
                    margin: 3px 0 2px;
                  }
                  .alamo-grad-labels {
                    display: flex;
                    justify-content: space-between;
                    font-size: 10px;
                    color: #475569;
                  }
                  .alamo-legend-meta {
                    margin-top: 5px;
                    padding-top: 4px;
                    border-top: 1px solid #e2e8f0;
                    font-size: 10px;
                    color: #64748b;
                  }
                  @media (hover: none), (max-width: 768px) {
                    .leaflet-tooltip {
                      display: none !important;
                    }
                    .leaflet-control-layers {
                      max-width: 78vw;
                      font-size: 12px;
                    }
                    .alamo-legend {
                      bottom: 24px;
                      padding: 6px 8px;
                      font-size: 10px;
                    }
                  }
                </style>
                <script>
                  window.addEventListener("load", function () {
                    if (window.innerWidth <= 768) {
                      document.querySelectorAll(".leaflet-control-layers-expanded").forEach(function (el) {
                        el.classList.remove("leaflet-control-layers-expanded");
                      });
                    }
                  });
                </script>
                """
            )
        )
        return m

    popup_style = (
        "background-color: white; color: #222; font-family: -apple-system, BlinkMacSystemFont, Arial, sans-serif; "
        "font-size: 12px; padding: 8px; max-width: min(320px, 74vw); white-space: normal;"
    )

    updated_stamp = today.strftime("%b %d, %Y")
    max_richness = max(int(hex_summary["species_richness"].max()), 1)

    # Map 1: Richness & Gaps
    m1 = init_base_map()
    r_cmap = cm.linear.YlGnBu_09.scale(1, max_richness)
    r_cmap.caption = "Species Richness"

    fg_rich = folium.FeatureGroup(name="Species Richness", show=True)
    folium.GeoJson(
        make_geojson(hex_summary),
        style_function=lambda f: {"fillColor": r_cmap(f["properties"]["species_richness"]), "color": "#333", "weight": 0.8, "fillOpacity": 0.65},
        tooltip=GeoJsonTooltip(fields=["species_richness", "total_obs", "h3_cell"], aliases=["Richness:", "Obs:", "Cell:"]),
        popup=GeoJsonPopup(fields=["species_richness", "total_obs", "h3_cell"], aliases=["Richness:", "Obs:", "Cell:"], max_width=280),
    ).add_to(fg_rich)
    fg_rich.add_to(m1)

    fg_gaps = folium.FeatureGroup(name="Bio-Gaps (<= 5 Obs)", show=False)
    folium.GeoJson(
        make_geojson(hex_summary[hex_summary["is_under_surveyed"]]),
        style_function=lambda f: {"fillColor": "#ff7800", "color": "#d95f02", "weight": 1.5, "fillOpacity": 0.5},
        tooltip=GeoJsonTooltip(fields=["total_obs", "species_richness", "h3_cell"], aliases=["Obs:", "Richness:", "Cell:"]),
        popup=GeoJsonPopup(fields=["total_obs", "species_richness", "h3_cell"], aliases=["Obs:", "Richness:", "Cell:"], max_width=280),
    ).add_to(fg_gaps)
    fg_gaps.add_to(m1)

    m1.get_root().html.add_child(
        folium.Element(
            f"""
            <div class="alamo-legend">
              <div class="alamo-legend-title">Species Richness (H3 Res 8)</div>
              <div class="alamo-grad-bar"></div>
              <div class="alamo-grad-labels"><span>1 sp</span><span>{max_richness:,} spp</span></div>
              <div class="alamo-legend-row">
                <span class="alamo-swatch" style="background:#ff7800;"></span>
                <span>Bio-Gaps (&le; 5 obs)</span>
              </div>
              <div class="alamo-legend-meta">Rolling 12-mo &middot; Updated {updated_stamp}</div>
            </div>
            """
        )
    )

    folium.LayerControl(collapsed=False).add_to(m1)
    m1.save(str(RICHNESS_MAP_HTML))

    # Map 2: Invasives & SGCN
    m2 = init_base_map()

    # 1. Invasive Pressure Layer
    inv_cells = hex_summary[hex_summary["invasive_richness"] > 0]
    if not inv_cells.empty:
        fg_inv = folium.FeatureGroup(name="Invasive Pressure", show=True)
        folium.GeoJson(
            make_geojson(inv_cells),
            style_function=lambda f: {
                "fillColor": "#e41a1c",
                "color": "#800026",
                "weight": 1.2,
                "fillOpacity": 0.65,
            },
            tooltip=GeoJsonTooltip(
                fields=["invasive_richness", "invasive_list", "h3_cell"],
                aliases=["Invasives Count:", "Species:", "Cell:"],
                style=popup_style,
            ),
            popup=GeoJsonPopup(
                fields=["invasive_richness", "invasive_list", "h3_cell"],
                aliases=["Invasives Count:", "Species:", "Cell:"],
                max_width=300,
            ),
        ).add_to(fg_inv)
        fg_inv.add_to(m2)

    # 2. SGCN Refugia Layer
    sgcn_cells = hex_summary[hex_summary["sgcn_richness"] > 0]
    if not sgcn_cells.empty:
        fg_sgcn = folium.FeatureGroup(name="SGCN Refugia", show=True)
        folium.GeoJson(
            make_geojson(sgcn_cells),
            style_function=lambda f: {
                "fillColor": "#2b8cbe",
                "color": "#014636",
                "weight": 1.2,
                "fillOpacity": 0.65,
            },
            tooltip=GeoJsonTooltip(
                fields=["sgcn_richness", "sgcn_list", "h3_cell"],
                aliases=["SGCN Count:", "Species:", "Cell:"],
                style=popup_style,
            ),
            popup=GeoJsonPopup(
                fields=["sgcn_richness", "sgcn_list", "h3_cell"],
                aliases=["SGCN Count:", "Species:", "Cell:"],
                max_width=300,
            ),
        ).add_to(fg_sgcn)
        fg_sgcn.add_to(m2)

    # 3. Direct Threat / Overlap Layer (SGCN + Invasives in Same Cell)
    overlap_cells = hex_summary[
        (hex_summary["sgcn_richness"] > 0) & (hex_summary["invasive_richness"] > 0)
    ]
    if not overlap_cells.empty:
        fg_overlap = folium.FeatureGroup(
            name="Direct Threat (SGCN + Invasives Present)", show=False
        )
        folium.GeoJson(
            make_geojson(overlap_cells),
            style_function=lambda f: {
                "fillColor": "#ff00ff",  # Vibrant magenta
                "color": "#4a004a",
                "weight": 2.0,
                "fillOpacity": 0.65,
            },
            tooltip=GeoJsonTooltip(
                fields=["sgcn_list", "invasive_list", "h3_cell"],
                aliases=["SGCN at Risk:", "Invasives Present:", "Cell ID:"],
                style=popup_style,
            ),
            popup=GeoJsonPopup(
                fields=["sgcn_list", "invasive_list", "h3_cell"],
                aliases=["SGCN at Risk:", "Invasives Present:", "Cell ID:"],
                max_width=300,
            ),
        ).add_to(fg_overlap)
        fg_overlap.add_to(m2)

    m2.get_root().html.add_child(
        folium.Element(
            f"""
            <div class="alamo-legend">
              <div class="alamo-legend-title">Conservation Threats (H3 Res 8)</div>
              <div class="alamo-legend-row">
                <span class="alamo-swatch" style="background:#e41a1c;"></span>
                <span>Invasive Pressure</span>
              </div>
              <div class="alamo-legend-row">
                <span class="alamo-swatch" style="background:#2b8cbe;"></span>
                <span>SGCN Refugia</span>
              </div>
              <div class="alamo-legend-row">
                <span class="alamo-swatch" style="background:#ff00ff;"></span>
                <span>Direct Threat Overlap</span>
              </div>
              <div class="alamo-legend-meta">Rolling 12-mo &middot; Updated {updated_stamp}</div>
            </div>
            """
        )
    )

    folium.LayerControl(collapsed=False).add_to(m2)
    m2.save(str(THREATS_MAP_HTML))

    print("Pipeline executed successfully and datasets updated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bexar County iNaturalist H3 Conservation Map Builder")
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip fetching new iNaturalist observations and rebuild maps from the local parquet baseline.",
    )
    args = parser.parse_args()
    build_maps(skip_fetch=args.skip_fetch)
