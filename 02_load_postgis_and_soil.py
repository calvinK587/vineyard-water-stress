import geopandas as gpd
import pandas as pd
import requests
import os
from dotenv import load_dotenv
from shapely.geometry import box
from sqlalchemy import create_engine, text

# 1: connect to local postGIS database
load_dotenv()
db_password = os.getenv("DB_PASSWORD")

if not db_password:
    raise ValueError("Missing DB_PASSWORD. Set it in your local .env file.")

DB_URL = "postgresql+psycopg://postgres:{db_password}@localhost:5432/vineyard_db"
engine = create_engine(DB_URL)

with engine.begin() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;")) 

# 2: load vineyard blocks into postgis
print("Reading vineyard_blocks.gpkg...", flush=True)
vineyards = gpd.read_file("crop_mapping_2024/vineyard_blocks.gpkg")
vineyards["block_id"] = range(1, len(vineyards) + 1)
vineyards.columns = [col.lower() for col in vineyards.columns]

print("Writing vineyard_blocks table to PostGIS...", flush=True)
vineyards.to_postgis(
    name="vineyard_blocks",
    con=engine,
    if_exists="replace",
    index=False
)

# 3. fetch USDA SSURGO data via official USDA REST API
print("Querying USDA SSURGO soil polygons for vineyard bounding box...")

# get bounding box in WGS84 (EPSG:4326)
minx, miny, maxx, maxy = vineyards.to_crs(epsg=4326).total_bounds

# convert bounds into a Well_Known Text polygon string
bbox_wkt = box(minx, miny, maxx, maxy).wkt

# write SQL query that runs on USDA Soil Data Access cloud server
usda_sql = f"""
SELECT
    mp.mukey,
    ma.aws0100wta,
    ma.drclassdcd,
    mp.mupolygongeo.STAsText() AS wkt_geom
FROM mupolygon mp
JOIN muaggatt ma
    ON mp.mukey = ma.mukey
WHERE mp.mupolygongeo.STIntersects(geometry::STGeomFromText('{bbox_wkt}', 4326)) = 1
"""

# send query to USDA REST endpoint
sda_url = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
response = requests.post(
    sda_url,
    data={"format": "JSON+COLUMNNAME", "query": usda_sql},
    timeout=90
)

if not response.ok:
    raise RuntimeError(f"USDA API Error {response.status_code}: {response.text}")

# parse JSON response into GeoDataFrame
raw_table = response.json()["Table"]
col_names = raw_table[0]
data_rows = raw_table[1:]

soil_df = pd.DataFrame(data_rows, columns=col_names)

# convert water storage from string to float
soil_df["aws0100wta"] = pd.to_numeric(soil_df["aws0100wta"], errors="coerce")

# convert WKT text column into real Shapely polygons and build GeoDataFrame
# reproject soil polygons to EPSG:3310 (California Albers) to match vineyard_blocks
soil_full = gpd.GeoDataFrame(
    soil_df.drop(columns=["wkt_geom"]),
    geometry=gpd.GeoSeries.from_wkt(soil_df["wkt_geom"]),
    crs="EPSG:4326"
).to_crs(epsg=3310)

soil_full.columns = [col.lower() for col in soil_full.columns]

print(f"Downloaded {len(soil_full)} soil polygons. Writing soil_units table to PostGIS...", flush=True)
soil_full.to_postgis(
    name="soil_units",
    con=engine,
    if_exists="replace",
    index=False
)

# run spatial QA/QC and area-weighted soil join in postgis SQL
print("Running spatial SQL QA/QC and area-weighted soil join...", flush=True)
spatial_sql = """
-- repair any invalid polygon self-interactions
UPDATE vineyard_blocks SET geometry = ST_MakeValid(geometry) WHERE NOT ST_IsValid(geometry);
UPDATE soil_units SET geometry = ST_MakeValid(geometry) WHERE NOT ST_IsValid(geometry);

-- create spatial indexes (GIST) to speed up spatial joins
CREATE INDEX IF NOT EXISTS idx_vineyards_geom ON vineyard_blocks USING GIST (geometry);
CREATE INDEX IF NOT EXISTS idx_soil_geom ON soil_units USING GIST (geometry);

-- area-weighted spatial join
DROP TABLE IF EXISTS vineyard_soil_profile;
CREATE TABLE vineyard_soil_profile AS
SELECT
    v.block_id,
    v.county,
    v.acres,
    SUM(s.aws0100wta * ST_Area(ST_Intersection(v.geometry, s.geometry)))
        / NULLIF(SUM(ST_Area(ST_Intersection(v.geometry, s.geometry))), 0) AS weighted_aws_100cm,
    (ARRAY_AGG(s.drclassdcd ORDER BY ST_Area(ST_Intersection(v.geometry, s.geometry)) DESC))[1] AS dominant_drainage,
    v.geometry
FROM vineyard_blocks v
JOIN soil_units s
    ON ST_Intersects(v.geometry, s.geometry)
WHERE s.aws0100wta IS NOT NULL
GROUP BY v.block_id, v.county, v.acres, v.geometry;
"""

with engine.begin() as conn:
    conn.execute(text(spatial_sql))

preview = gpd.read_postgis(
    "SELECT * FROM vineyard_soil_profile LIMIT 5",
    con=engine,
    geom_col="geometry"
)
print("\nPreview of joined vineyard + soil table:")
print(preview[["block_id", "county", "acres", "weighted_aws_100cm", "dominant_drainage"]])