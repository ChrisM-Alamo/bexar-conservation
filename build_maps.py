import argparse
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional
from zoneinfo import ZoneInfo

import branca.colormap as cm
import folium
from folium.features import GeoJsonTooltip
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


def load_watchlist_names(csv_path: Path, tier_filter: Optional[str] = None) -> List[str]:
    """Loads whitespace-trimmed scientific names from an external CSV watchlist."""
    if not csv_path.exists():
        print(f"Warning: {csv_path.name} not found. Proceeding with an empty watchlist.")
        return []

    wl = pd.read_csv(csv_path)
    if "scientific_name" not in wl.columns:
        print(f"Warning: {csv_path.name} missing 'scientific_name' column. Proceeding with an empty watchlist.")
        return []

    if tier_filter and "priority_tier" in wl.columns:
        wl = wl[wl["priority_tier"].astype(str).str.contains(tier_filter, case=False, na=False)]

    names = (
        wl["scientific_name"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    names = [n for n in names.drop_duplicates().tolist() if n]
    print(f"Loaded {len(names)} taxa from {csv_path.name}" + (f" (tier filter: {tier_filter})" if tier_filter else "") + ".")
    return names


def match_watchlist_taxa(scientific_names: pd.Series, watchlist_taxa: List[str]) -> pd.Series:
    """Matches exact species or genus-level prefixes safely against whitespace-trimmed scientific names."""
    if not watchlist_taxa:
        return pd.Series(False, index=scientific_names.index)

    cleaned = scientific_names.fillna("").astype(str).str.strip()
    pattern = r"^(?:" + "|".join(re.escape(name) for name in watchlist_taxa) + r")(?:\s|$)"
    return cleaned.str.contains(pattern, case=False, regex=True, na=False)


def build_maps(skip_fetch: bool = False) -> None:
    texas_invasives = load_watchlist_names(INVASIVE_WATCHLIST_CSV)
    texas_sgcn = load_watchlist_names(PRIORITY_WATCHLIST_CSV, tier_filter="SGCN")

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
    df["is_invasive"] = match_watchlist_taxa(df["scientific_name"], texas_invasives)
    df["is_sgcn"] = match_watchlist_taxa(df["scientific_name"], texas_sgcn)
    print(f"Matched {int(df['is_invasive'].sum()):,} invasive obs and {int(df['is_sgcn'].sum()):,} SGCN obs.")

    df["h3_cell"] = df.apply(lambda r: h3.latlng_to_cell(r["latitude"], r["longitude"], H3_RESOLUTION), axis=1)

    hex_summary = df.groupby("h3_cell").agg(
        total_obs=("id", "count"),
        species_richness=("scientific_name", "nunique"),
        invasive_obs=("is_invasive", "sum"),
        sgcn_obs=("is_sgcn", "sum"),
    ).reset_index()

    inv_richness = df[df["is_invasive"]].groupby("h3_cell")["scientific_name"].agg(
        invasive_richness="nunique",
        invasive_list=lambda names: ", ".join(sorted(names.unique())),
    ).reset_index()

    sgcn_richness = df[df["is_sgcn"]].groupby("h3_cell")["scientific_name"].agg(
        sgcn_richness="nunique",
        sgcn_list=lambda names: ", ".join(sorted(names.unique())),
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
        return m

    # Map 1: Richness & Gaps
    m1 = init_base_map()
    r_cmap = cm.linear.YlGnBu_09.scale(1, max(hex_summary["species_richness"].max(), 1))
    r_cmap.caption = "Species Richness"

    fg_rich = folium.FeatureGroup(name="Species Richness", show=True)
    folium.GeoJson(
        make_geojson(hex_summary),
        style_function=lambda f: {"fillColor": r_cmap(f["properties"]["species_richness"]), "color": "#333", "weight": 0.8, "fillOpacity": 0.65},
        tooltip=GeoJsonTooltip(fields=["species_richness", "total_obs", "h3_cell"], aliases=["Richness:", "Obs:", "Cell:"]),
    ).add_to(fg_rich)
    fg_rich.add_to(m1)

    fg_gaps = folium.FeatureGroup(name="Bio-Gaps (<= 5 Obs)", show=False)
    folium.GeoJson(
        make_geojson(hex_summary[hex_summary["is_under_surveyed"]]),
        style_function=lambda f: {"fillColor": "#ff7800", "color": "#d95f02", "weight": 1.5, "fillOpacity": 0.5},
        tooltip=GeoJsonTooltip(fields=["total_obs", "species_richness", "h3_cell"], aliases=["Obs:", "Richness:", "Cell:"]),
    ).add_to(fg_gaps)
    fg_gaps.add_to(m1)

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
                style="background-color: white; color: #222; font-family: arial; font-size: 12px; padding: 10px; max-width: 320px; white-space: normal;",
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
                style="background-color: white; color: #222; font-family: arial; font-size: 12px; padding: 10px; max-width: 320px; white-space: normal;",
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
                style="background-color: white; color: #222; font-family: arial; font-size: 12px; padding: 10px; max-width: 340px; white-space: normal;",
            ),
        ).add_to(fg_overlap)
        fg_overlap.add_to(m2)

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
