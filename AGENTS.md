# AGENTS.md — Project ALAMO (Alamo Landscape & Acoustic Monitoring Observatory)

This repository supports wildlife conservation GIS and acoustic telemetry workflows for Bexar County / San Antonio, Texas (including BirdWeather PUC station API and offline microSD deployments).

## Core Engineering & GIS Standards

1. **Spatial Indexing: Uber H3 Resolution 8**
   - Always index and aggregate spatial detections using **Uber H3 Resolution 8**.
   - Use the `h3` v4+ API (`h3.latlng_to_cell(lat, lon, 8)` and `h3.cell_to_boundary(h3_idx)`).
   - Convert `(lat, lon)` H3 cell boundaries to `(lon, lat)` when constructing GeoJSON / `shapely.geometry.Polygon` geometries.

2. **Basemap Tiles: Exact Case-Sensitive USGS Topo URL**
   - Always use the exact case-sensitive USGS National Map Topographic tile endpoint:
     `https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}`
   - Include attribution:
     `Tiles courtesy of the <a href="https://usgs.gov/">U.S. Geological Survey</a>`
   - Do not modify the capitalization of `USGSTopo` or `MapServer`.

3. **Cross-Platform File Paths: `pathlib.Path`**
   - Always use `pathlib.Path` for file, directory, and output path operations to ensure seamless Windows and macOS compatibility.
   - Resolve relative project files from `Path(__file__).resolve().parent` rather than relying on fragile working-directory assumptions or raw `os.path` string joins.

4. **Timezone Handling: `America/Chicago`**
   - Parse raw timestamps as UTC (`utc=True`) and convert them to `America/Chicago` before extracting calendar dates, aggregating daily summaries, or logging alerts.

5. **Decoupled Species Watchlists (CSV)**
   - Never hardcode species priority lists inside Python scripts.
   - Maintain species watchlists in external CSV files (e.g., `bexar_priority_watchlist.csv`) and join them dynamically on whitespace-trimmed `scientific_name`.
   - Degrade gracefully with a warning if a watchlist CSV is missing.

6. **Secrets & Environment Variables**
   - Store credentials (such as `BIRDWEATHER_TOKEN`) in a local `.env` file that is gitignored.
   - Load environment variables via `python-dotenv` (`load_dotenv()`) and access them with `os.getenv(...)`. Never hardcode or print tokens.

7. **Outputs & Local Environment**
   - Place generated telemetry maps, dashboards, and summaries under `output/` (tracked so GitHub Actions can publish updated outputs).
   - Develop and run scripts using the local `.venv/` virtual environment (ignored by Git) and keep dependencies listed in `requirements.txt`.
