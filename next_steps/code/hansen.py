# Hansen Global Forest Change v1.11: tree cover in 2000 and forest loss 2001-2020 (before the 2021 fires)
# inside the burned part of every analysis cell. Pre-fire information only: loss year 21 (2021) is the fire itself
# and later years are after the prediction cut-off, so both are excluded.
import glob, math, sys, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask
META = sys.argv[1]; OUT = sys.argv[2]
URL = "/vsicurl/https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_{layer}_{lat}N_{lon:03d}E.tif"
rows = []
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
    for path in sorted(glob.glob(f"{META}/*/analysis_cells.geojson")):
        cells = gpd.read_file(path).to_crs("EPSG:4326")
        minx, miny, maxx, maxy = cells.total_bounds
        tiles = {(int(math.ceil(y / 10) * 10), int(math.floor(x / 10) * 10)) for x in (minx, maxx) for y in (miny, maxy)}
        assert len(tiles) == 1, (path, tiles)
        lat, lon = tiles.pop()
        arrs = {}
        for layer in ["treecover2000", "lossyear"]:
            with rasterio.open(URL.format(layer=layer, lat=lat, lon=lon)) as src:
                win = from_bounds(minx, miny, maxx, maxy, src.transform).round_offsets().round_lengths()
                arrs[layer] = src.read(1, window=win, boundless=True, fill_value=0); tr = src.window_transform(win)
        for _, c in cells.iterrows():
            inside = ~geometry_mask([c.geometry], arrs["lossyear"].shape, tr, all_touched=False)
            tc = arrs["treecover2000"][inside].astype(float); ly = arrs["lossyear"][inside]
            n = tc.size
            rows.append({"fire_id": c.fire_id, "cell_id": c.cell_id, "hansen_px": n,
                         "treecover2000": tc.mean() if n else np.nan,
                         "loss_2001_2020": float(((ly >= 1) & (ly <= 20)).mean()) if n else np.nan,
                         "loss_2011_2020": float(((ly >= 11) & (ly <= 20)).mean()) if n else np.nan,
                         "loss_2021": float((ly == 21).mean()) if n else np.nan})
        print(path.split("/")[-2], f"{lat}N_{lon:03d}E", len(cells), "cells", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
