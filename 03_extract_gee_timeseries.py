import json
import time
import ee
import geopandas as gpd
import pandas as pd
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# 1. configuration & initilize earth engine
load_dotenv()

db_password = os.getenv("DB_PASSWORD")
gee_project_id = os.getenv("GEE_PROJECT_ID")

if not db_password:
    raise ValueError("Missing DB_PASSWORD. Set it in your local .env file.")
if not gee_project_id:
    raise ValueError("Missing GEE_PROJECT_ID. Set it in your local .env file.")

GEE_PROJECT_ID = gee_project_id
DB_URL = "postgresql+psycopg://postgres:{db_password}@localhost:5432/vineyard_db"

# initilize earth engine API
ee.Initialize(project=GEE_PROJECT_ID)
engine = create_engine(DB_URL)

# growing season months to sample (April = budbreak/shoot growth -> October = harvest)
YEAR = 2024
MONTHS = [4, 5, 6, 7, 8, 9, 10]

# 2. load vineyard polygons from postgis & convert to GEE featurecollection
print("Reading vineyard_blocks from PostGIS...", flush=True)

blocks_gdf = gpd.read_postgis(
    "SELECT block_id, ST_Force2D(geometry) AS geometry FROM vineyard_blocks ORDER BY block_id;",
    con=engine,
    geom_col="geometry"
).to_crs(epsg=4326)

print(f"Loaded {len(blocks_gdf)} vineyard blocks.", flush=True)

# 3. define sentinel-2 cloud masking & vegetation/water indices
def mask_s2_scl(image):
    """
    Mask clouds, cloud shadows, and snow using Sentinel-2 Level-2A SCL (Scene Classification Layer)
    then scale surface reflectance bands by 0.0001.
    SCL classes kept: 4 (Vegetation, 5 (Bare Soils), 6 (Water), 7 (Unclassified).
    """

    scl = image.select("SCL")
    clear_mask = (
        scl.eq(4)
        .Or(scl.eq(5))
        .Or(scl.eq(6))
        .Or(scl.eq(7))
    )
    # apply mask and scale optical/SWIR bands (B2..B11) from 0-10000 to 0.0-1.0
    scaled = image.select(["B2", "B3", "B4", "B8", "B11"]).multiply(0.0001)
    return scaled.updateMask(clear_mask).copyProperties(image, ["system:time_start"])

def add_vineyard_indices(image):
    """
    Compute two key viticulture remote sensing indices:
    - NDVI = (NIR - Red) / (NIR + Red)   -> B8 and B4 (10m resolution): Canopy vigor & biomass
    - NDWI = (NIR - SWIR) / (NIR + SWIR) -> B8 and B11 (Gao 1996): Leaf/canopy water content
    """

    ndvi = image.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndwi = image.normalizedDifference(["B8", "B11"]).rename("ndwi")
    return image.addBands([ndvi, ndwi])

# load harmonized sentinel-2 surface reflectance collection
s2_collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
    .map(mask_s2_scl)
    .map(add_vineyard_indices)
)

# 4. extract monthly zonal means in batches (prevents GEE payload timeouts)
BATCH_SIZE = 100 # process 100 polygons per request (~5 fast batches for 500 blocks)
all_records = []

for start_idx in range(0, len(blocks_gdf), BATCH_SIZE):
    batch_gdf = blocks_gdf.iloc[start_idx : start_idx + BATCH_SIZE]
    batch_num = (start_idx // BATCH_SIZE) + 1
    total_batches = (len(blocks_gdf) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"Processing batch {batch_num}/{total_batches} (blocks {start_idx + 1}..{start_idx + len(batch_gdf)})...", flush=True)

    # convert GeoDataFrame slice into GEE FeatureCollection via GeoJSON
    geojson_dict = json.loads(batch_gdf.to_json())
    ee_fc = ee.FeatureCollection(geojson_dict)

    for month in MONTHS:
        start_date = ee.Date.fromYMD(YEAR, month, 1)
        end_date = start_date.advance(1, "month")

        # create cloud-free monthly median composite for NDVI and NDWI
        monthly_img = (
            s2_collection
            .filterBounds(ee_fc.geometry())
            .filterDate(start_date, end_date)
            .select(["ndvi", "ndwi"])
            .median()
        )

        # zonal stats: mean NDVI and NDWI for each vineyard polygon at 10m scale
        reduced_fc = monthly_img.reduceRegions(
            collection=ee_fc,
            reducer=ee.Reducer.mean(),
            scale=10
        )

        # pull results back from Google's servers
        features = reduced_fc.getInfo()["features"]
        for feat in features:
            props = feat["properties"]
            all_records.append({
                "block_id": props["block_id"],
                "year": YEAR,
                "month": month,
                "obs_date": f"{YEAR}-{month:02d}-15",
                "mean_ndvi": props.get("ndvi"),
                "mean_ndwi": props.get("ndwi"),
            })

    time.sleep(0.5) # brief pause between batches

# 5. save time series to postgis
ts_df = pd.DataFrame(all_records)
ts_df["obs_date"] = pd.to_datetime(ts_df["obs_date"]).dt.date
ts_df["mean_ndvi"] = pd.to_numeric(ts_df["mean_ndvi"], errors="coerce").round(4)
ts_df["mean_ndwi"] = pd.to_numeric(ts_df["mean_ndwi"], errors="coerce").round(4)

print(f"Writing {len(ts_df)} block-month rows to PostGIS table 'vineyard_ndvi_ndwi'...", flush=True)

ts_df.to_sql(
    name="vineyard_ndvi_ndwi",
    con=engine,
    if_exists="replace",
    index=False
)

# Add index on block_id and month for fast SQL joins with vineyard_soil_profile
with engine.begin() as conn:
    conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ts_block_month ON vineyard_ndvi_ndwi (block_id, month);"))

print("\nPreview of vineyard_ndvi_ndwi:")
print(ts_df.head(10).to_string(index=False))