# Muğla 2021 · Processing EFFIS fires by ID

Extract the entire folder and open the `01_select_and_run.ipynb` file (located in the root directory) in Jupyter. If any packages are missing, run `%pip install -r requirements-wildfire.txt` within this folder and restart the kernel.

## 01 · Select candidates

The first code cell reads the EFFIS shapefile. It identifies records where the `FIREDATE` year is 2021, the location is within the province of Muğla, and the `AREA_HA` value exceeds 1,000; these are displayed in the `marmaris_2021_above_1000HA` table. You can use the same cell by either utilizing the Turkey subset provided in the package or by specifying your own `.shp` file in the `source_shp` setting.

By default, the second cell selects all IDs present in the table. To process a subset, uncomment and edit the `candidate_ids = [51935, 52429]` example. Each selected fire—along with its corresponding polygon—is saved to a file named `data/raw/fires/mugla_2021_<id>.geojson`. The selection table can be found at `data/metadata/candidate_fires.csv`.

In the final cell, verify your Earth Engine project name and execute the cell. Steps 02 and 03 will run as separate Python processes for each individual fire. You can locate the results in directories labeled with the respective `fire_id`.

## 02 · Collect data for each fire

Use the EFFIS start and end dates. Retrieve detections from the NASA FIRMS VIIRS-SNPP Turkey archive that fall within the specified date range and polygon, and save them to `data/raw/firms/<fire_id>_viirs_snpp.csv`. A detection count of zero is a valid result. Download Sentinel-2 scenes for five time periods. Retrieve daily temperature and precipitation data from ERA5-Land. Raw satellite data is stored under `data/raw/sentinel2/<fire_id>`, while daily climate data is kept under `data/raw/climate`.

## 03 · Process each fire individually

Calculate the SCL mask, 20 m alignment, NDVI/NBR, daily and period-based composites, dNBR, climate data cleaning, and 1 km grid cell summaries. The file `data/processed/tables/<fire_id>/predictors.csv` contains the input features; `may_targets.csv` includes the target data for the first full month of May, as well as for the Mays occurring two and four years later. For grid cells and time periods lacking cloud-free observations, consult the quality report.

The status of batch processing is tracked in `data/metadata/batch_status.csv`, with `collection.log` and `preprocessing.log` files stored under `data/metadata/<fire_id>`. If a fire results in an error, the process moves on to the next one. Re-running the final grid cell triggers a re-processing of the candidates, utilizing any existing, compatible raw files. For large-scale events, the downloading and processing stages are time-consuming.
