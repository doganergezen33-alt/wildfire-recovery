from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]          # repository root
WORK = ROOT / "follow_up_analyses" / "work"; WORK.mkdir(exist_ok=True)  # intermediate files
# Pre-fire land cover (ESA WorldCover 2020, 10 m) inside the burned part of every analysis cell.
import glob, math, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask
META = str(ROOT / "data" / "metadata")
URL = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_N{lat:02d}E{lon:03d}_Map.tif"
CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water", 90: "wetland"}
rows = []
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
    for path in sorted(glob.glob(f"{META}/*/analysis_cells.geojson")):
        cells = gpd.read_file(path).to_crs("EPSG:4326")
        minx, miny, maxx, maxy = cells.total_bounds
        tiles = {(int(math.floor(y / 3) * 3), int(math.floor(x / 3) * 3)) for x in (minx, maxx) for y in (miny, maxy)}
        assert len(tiles) == 1, (path, tiles)  # every fire lies inside one 3x3 degree tile
        lat, lon = tiles.pop()
        with rasterio.open(URL.format(lat=lat, lon=lon)) as src:
            win = from_bounds(minx, miny, maxx, maxy, src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win, boundless=True, fill_value=0); tr = src.window_transform(win)
        for _, c in cells.iterrows():
            inside = ~geometry_mask([c.geometry], arr.shape, tr, all_touched=False)
            vals = arr[inside]; n = vals.size
            r = {"fire_id": c.fire_id, "cell_id": c.cell_id, "n_px": n}
            for k, v in CLASSES.items(): r[v] = float((vals == k).mean()) if n else np.nan
            rows.append(r)
        print(path.split("/")[-2], f"N{lat}E{lon}", len(cells), "cells", flush=True)
pd.DataFrame(rows).to_csv(str(WORK) + "/worldcover_cells.csv", index=False)
