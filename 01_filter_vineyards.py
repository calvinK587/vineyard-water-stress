import geopandas as gpd

# filter to active vineyards in San Joaquin County
gdf = gpd.read_file("crop_mapping_2024/i15_Crop_Mapping_2024_Provisional.shp",
                    where="CLASS2 = 'V' AND MAIN_CROP = 'V' AND COUNTY = 'San Joaquin'")

vineyards = gdf.to_crs(epsg=3310) # reproject CRS
vineyards["acres"] = vineyards.geometry.area / 4046.856 # create new column acres
vineyards = vineyards[vineyards["acres"] >= 5].head(500)

kept_cols = ["COUNTY", "CLASS2", "CROPTYP2", "MAIN_CROP", "acres", "geometry"]
vineyards[kept_cols].to_file("crop_mapping_2024/vineyard_blocks.gpkg", driver="GPKG")

print(vineyards[kept_cols].head())