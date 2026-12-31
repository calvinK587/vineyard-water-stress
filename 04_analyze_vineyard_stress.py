import geopandas as gpd
import numpy as np
import pandas as pd
import os
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import KFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, cross_val_score
from xgboost import XGBRegressor

# 1. connect to postgis & engineer seasonal features via SQL
load_dotenv()
db_password = os.getenv("DB_PASSWORD")

if not db_password:
    raise ValueError("Missing DB_PASSWORD. Set it in your local .env file.")

DB_URL = f"postgresql+psycopg://postgres:{db_password}@localhost:5432/vineyard_db"
engine = create_engine(DB_URL)

print("Joining soil profiles with Sentinel-2 NDVI/NDWI time series in PostGIS...", flush=True)

# aggregate monthly Sentinel-2 observations into agronomic phenology metrics:
# - spring peak (May-Jun): maximum canopy vigor and water status after spring rains
# - summer trough (Aug-Sep): Peak heat stress before harvest
# - drawdown (Peak - Trough): how sharply canopy water content drops over summer

feature_sql = """
WITH seasonal_rs AS (
    SELECT
        block_id,
        AVG(mean_ndvi) FILTER (WHERE month IN (5, 6)) AS spring_ndvi,
        AVG(mean_ndvi) FILTER (WHERE month IN (8, 9)) AS summer_ndvi,
        AVG(mean_ndwi) FILTER (WHERE month IN (5, 6)) AS spring_ndwi,
        AVG(mean_ndwi) FILTER (WHERE month IN (8, 9)) AS summer_ndwi,
        (AVG(mean_ndwi) FILTER (WHERE month IN (5, 6))
        - AVG(mean_ndwi) FILTER (WHERE month IN (8, 9))) AS ndwi_drawdown,
        (AVG(mean_ndvi) FILTER (WHERE month IN (5, 6))
        - AVG(mean_ndvi) FILTER (WHERE month IN (8, 9))) AS ndvi_drawdown
    FROM vineyard_ndvi_ndwi
    GROUP BY block_id
)
SELECT
    s.block_id,
    s.county,
    s.acres,
    s.weighted_aws_100cm,
    s.dominant_drainage,
    r.spring_ndvi,
    r.summer_ndvi,
    r.spring_ndwi,
    r.summer_ndwi,
    r.ndwi_drawdown,
    r.ndvi_drawdown,
    s.geometry
FROM vineyard_soil_profile s
JOIN seasonal_rs r
    ON s.block_id = r.block_id
WHERE r.summer_ndwi IS NOT NULL
    AND r.spring_ndwi IS NOT NULL;
"""

gdf = gpd.read_postgis(feature_sql, con=engine, geom_col="geometry")
print(f"Loaded {len(gdf)} complete vineyard blocks with soil + satellite features.", flush=True)

# 2. define preprocessing & three candidate models
# target: summer_ndwi (lower values = drier canopy / higher late-summer water stress)
# features: soil water holding capacity, drainage class, block acreage, and spring canopy baseline
num_features = ["weighted_aws_100cm", "acres", "spring_ndvi", "spring_ndwi"]
cat_features = ["dominant_drainage"]

X = gdf[num_features + cat_features]
y = gdf["summer_ndwi"]

# preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), num_features),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_features)
    ]
)

# Model 1: Ridge Regression
ridge_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", RidgeCV(alphas=np.logspace(-2, 3, 50)))
])

# Model 2: Elastic Net
enet_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
        alphas=np.logspace(-4, 1, 50),
        cv=5,
        random_state=42
    ))
])

# Model 3: Shallow Tuned XGBoost
xgb_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", XGBRegressor(
        n_estimators=150,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1
    ))
])

# 3. 5-fold cross-validation comparison (R^2, RMSE, MAE)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error"
}

models = {
    "Ridge Regression": ridge_pipe,
    "Elastic Net": enet_pipe,
    "Shallow XGBoost": xgb_pipe
}

results = []
for name, pipe in models.items():
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
    results.append({
        "Model": name,
        "Mean_CV_R2": round(scores["test_r2"].mean(), 4),
        "SD_CV_R2": round(scores["test_r2"].std(), 4),
        "Mean_CV_RMSE": round(-scores["test_rmse"].mean(), 4),
        "Mean_CV_MAE": round(-scores["test_mae"].mean(), 4)
    })

results_df = pd.DataFrame(results).sort_values("Mean_CV_RMSE", ascending=True)
print("\n5-Fold Cross-Validation Benchmark (Sorted by Lowest RMSE):")
print(results_df.to_string(index=False))

# obtain baseline RMSE for comparison
scores = cross_val_score(DummyRegressor(strategy="mean"), X, y,
                         cv=cv, scoring="neg_root_mean_squared_error")
print(f"\nBaseline RMSE: {-scores.mean()}")

# 4. out-of-fold predictions & model interpretability
gdf["oof_pred_ridge"] = cross_val_predict(ridge_pipe, X, y, cv=cv).round(4)

# compute out-of-fold stress anomalies (Actual - Out-of-Fold Expected)
# negative values = drier than expected given soil & spring baseline
gdf["stress_anomaly"] = (gdf["summer_ndwi"] - gdf["oof_pred_ridge"]).round(4)

# fit full models to inspect global feature coefficients & split importances
ridge_pipe.fit(X, y)
enet_pipe.fit(X, y)
xgb_pipe.fit(X, y)

feature_names = ridge_pipe.named_steps["prep"].get_feature_names_out()

# standardized lienar coeffs (ridge vs elastic net)
coef_comparison = pd.DataFrame({
    "Ridge_Coef": ridge_pipe.named_steps["model"].coef_,
    "ElasticNet_Coef": enet_pipe.named_steps["model"].coef_
}, index=feature_names).round(4)

best_l1 = enet_pipe.named_steps["model"].l1_ratio_
best_alpha = enet_pipe.named_steps["model"].alpha_
print(f"\nElastic Net Selected Hyperparameters -> l1_ratio: {best_l1:.2f}, alpha: {best_alpha:.5f}")
print("\nStandardized Linear Coefficients (Drivers of Summer NDWI):")
print(coef_comparison.sort_values("Ridge_Coef", ascending=False).to_string())

# xgboost gain-based feature importance
xgb_importance = pd.Series(
    xgb_pipe.named_steps["model"].feature_importances_,
    index=feature_names
).sort_values(ascending=False).round(4)
print("\nShallow XGBoost Feature Importances:")
print(xgb_importance.to_string())

# 5. write final analytical layer to postgis for qgis visualization
gdf.to_postgis(
    name="vineyard_stress_summary",
    con=engine,
    if_exists="replace",
    index=False
)

with engine.begin() as conn:
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS idx_stress_summary_geom
        ON vineyard_stress_summary USING GIST (geometry);
    """))

print("\nSaved 'vineyard_stress_summary' to PostGIS. Top 10- Water-Stressed Anomaly Blocks:")
cols_to_show = [
    "block_id", "acres", "weighted_aws_100cm", "dominant_drainage",
    "summer_ndwi", "oof_pred_ridge", "stress_anomaly"
]
print(gdf.sort_values("stress_anomaly").head(10)[cols_to_show].to_string(index=False))