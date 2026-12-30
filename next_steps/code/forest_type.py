# Copernicus Global Land Cover 100 m, epoch 2019 (the year before the 2020 embeddings; pre-fire):
# forest-type layer and discrete classification, inside the burned part of every analysis cell.
import glob, sys, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask
META = sys.argv[1]; OUT = sys.argv[2]
BASE = "/vsicurl/https://zenodo.org/api/records/3939050/files/PROBAV_LC100_global_v3.0.1_2019-nrt_{}_EPSG-4326.tif/content"
LAYERS = {"ft": "Forest-Type-layer", "dc": "Discrete-Classification-map"}
FT = {"needleleaf_evergreen": [1], "broadleaf_evergreen": [2], "broadleaf_deciduous": [4], "mixed_forest": [5]}
DC = {"closed_forest": list(range(111, 117)), "open_forest": list(range(121, 127)), "shrubs": [20],
      "herbaceous": [30], "cropland": [40]}
rows = []
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,/content", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
    for path in sorted(glob.glob(f"{META}/*/analysis_cells.geojson")):
        cells = gpd.read_file(path).to_crs("EPSG:4326")
        minx, miny, maxx, maxy = cells.total_bounds
        arr = {}
        for k, name in LAYERS.items():
            with rasterio.open(BASE.format(name)) as src:
                win = from_bounds(minx - 0.01, miny - 0.01, maxx + 0.01, maxy + 0.01, src.transform).round_offsets().round_lengths()
                arr[k] = src.read(1, window=win); tr = src.window_transform(win)
        for _, c in cells.iterrows():
            inside = ~geometry_mask([c.geometry], arr["ft"].shape, tr, all_touched=False)
            if inside.sum() == 0:
                inside = ~geometry_mask([c.geometry], arr["ft"].shape, tr, all_touched=True)
            ft, dc = arr["ft"][inside], arr["dc"][inside]; n = ft.size
            r = {"fire_id": c.fire_id, "cell_id": c.cell_id, "lc100_px": int(n)}
            for name, codes in FT.items(): r[name] = float(np.isin(ft, codes).mean()) if n else np.nan
            for name, codes in DC.items(): r[name] = float(np.isin(dc, codes).mean()) if n else np.nan
            rows.append(r)
        print(path.split("/")[-2], len(cells), "cells", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
