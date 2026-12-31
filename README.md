# Vineyard Water Stress & Vigor Monitoring (San Joaquin County, CA)

![Late-Summer Vineyard Water Stress Anomalies](outputs/vineyard_stress_map.png)

## Purpose
In California's Central Valley, late-summer canopy moisture comes down to a mix of soil water-holding capacity and irrigation scheduling. Raw satellite snapshots alone don't tell you whether a dry block is caused by sandy soil or an irrigation issue; you have to account for the soil underneath first.

I built this end-to-end geospatial pipeline to combine public crop boundaries, USDA soil surveys, and Sentinel-2 satellite imagery inside PostGIS. The goal is to predict how much canopy water each vineyard block *should* retain in late summer given its soil profile and spring baseline, then identify the blocks drying out faster than expected.

---

## How the Pipeline Works

The workflow runs across four numbered scripts backed by a local PostgreSQL/PostGIS database (`EPSG:3310`, California Albers):

1. **`01_filter_vineyards.py` - Crop Boundary Filtering**
   * Filters California DWR 2024 statewide crop mapping polygons down to 500 commercial vineyard blocks (`>= 5 acres`) in San Joaquin County and exports a clean GeoPackage.
2. **`02_load_postgis_and_soil.py` - PostGIS Warehouse & USDA SSURGO Spatial Join**
   * Loads the vineyard polygons into PostGIS, builds `GIST` spatial indexes, and queries intersecting soil map units directly from the USDA Soil Data Access (SDA) REST API.
   * Computes area-weighted available water storage (`0–100 cm`) and dominant drainage class for each block (`n = 499` matched blocks).
3. **`03_extract_gee_timeseries.py` - Sentinel-2 Remote Sensing via Google Earth Engine**
   * Masks clouds and shadows using Sentinel-2 Level-2A `SCL` bands and computes 10m **NDVI** (canopy vigor) and **NDWI** (leaf liquid water content).
   * Extracts monthly median zonal statistics across the 2024 growing season (`April–October`) in batches to avoid payload timeouts.
4. **`04_analyze_vineyard_stress.py` - SQL Feature Engineering & Water-Stress Modeling**
   * Aggregates monthly observations in SQL into spring peak (`May–June`) and late-summer trough (`August–September`) phenology metrics.
   * Evaluates Ridge Regression, Elastic Net, and shallow tuned XGBoost via 5-fold cross-validation, generates out-of-fold predictions (`cross_val_predict`), and saves `stress_anomaly` residuals back to PostGIS for QGIS mapping.

---

## Model Results & What They Mean

To avoid in-sample overfitting when flagging stress anomalies, all models were benchmarked using 5-fold cross-validation (`n = 499`):

| Model | Mean CV RMSE | Mean CV MAE | Mean CV R² | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Ridge Regression (`L2`)** | **0.0520** | **0.0408** | **0.6546** | **Lowest prediction error and best fold stability; used for anomaly scoring** |
| **Elastic Net (`l1_ratio = 0.10`)** | 0.0524 | 0.0412 | 0.6488 | Tuned strongly toward `L2`; dropped two neutral drainage categories |
| **Shallow XGBoost (`max_depth = 2`)** | 0.0581 | 0.0444 | 0.5711 | Overfit slightly relative to regularized linear models on `n = 499` continuous rows |

### Key Takeaways
* **Spring moisture carries into late summer:** `spring_ndwi` (`+0.0864` standardized coef) is by far the strongest predictor of late-summer canopy water status.
* **Dense spring canopies transpire more:** Holding initial moisture constant, higher `spring_ndvi` (`-0.0173`) is slightly associated with drier late-summer leaves, a classic water-demand trade-off during July–August heat waves.
* **Drainage extremes stand out:** Both *somewhat excessively drained* (`-0.0120`) and *very poorly drained* (`-0.0126`) soils show lower late-summer canopy moisture than well-drained loams, while near-zero weight on native `weighted_aws_100cm` (`-0.0046`) reflects active drip-irrigation compensation across commercial blocks.

---

## Setup & Reproduction

1. **Clone the repository and install dependencies:**
   ```bash
   pip install -r requirements.txt

2. **Set up PostgreSQL + PostGIS:**
	• Create a local database named vineyard_db.
	• Download the California DWR 2024 provisional crop mapping shapefile into crop_mapping_2024/.
3. **Configure environment variables:**
	• Create a .env file in the project root with the following contents:
        - DB_PASSWORD=your_postgres_password
        - GEE_PROJECT_ID=your-gcp-project-id
    • Authenticate Google Earth Engine once via earthengine authenticate
4. **Run the pipeline in order:**
    1. py 01_filter_vineyards.py
    2. py 02_load_postgis_and_soil.py
    3. py 03_extract_gee_timeseries.py
    4. py 04_analyze_vineyard_stress.py

## Tech Stack

- **Geospatial & Databases:** PostgreSQL, PostGIS, QGIS (`EPSG:3310`)
- **Remote Sensing & APIs:** Google Earth Engine (`COPERNICUS/S2_SR_HARMONIZED`), USDA Soil Data Access REST API
- **Python:** `geopandas`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `sqlalchemy`, `psycopg`, `earthengine-api`, `python-dotenv`